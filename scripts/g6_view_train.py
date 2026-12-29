#!/usr/bin/env python3
"""Play the G6 training sample in Viser with the old play-viewer controls."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import viser
from mjlab.viewer.viser import ViserMujocoScene
from mjlab.viewer.viser.reward_bar_panel import RewardBarPanel
from mjlab.viewer.viser.term_plotter import ViserTermPlotter

from train_mimic.tasks.tracking.mdp.g6_rewards import TERMS
from train_mimic.tasks.tracking.mdp.g6_controller import CONTROL_DT, EPISODE_SECONDS, G6ClimbEnv
from train_mimic.tasks.tracking.mdp.g6_sample import load_training_sampler
from train_mimic.tasks.tracking.mdp.ladder import episode_reward_caption

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "outputs/g6_train/cpu_smoke.pt"
CURRENT_COLOR = (38, 140, 255)
TARGET_COLOR = (255, 140, 26)
POINT_NAMES = ("left_hand", "right_hand", "left_foot", "right_foot", "head")
SPEED_MULTIPLIERS = [1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0]
REWARD_TERMS = (*TERMS, "total")
METRIC_TERMS = (
    "distance",
    "active_point",
    "swing_error",
    "stance_error",
    "ground_contact",
    "capture",
    "release_cause",
)


def load_play_policy(env: G6ClimbEnv, checkpoint: Path | None) -> Callable[[dict], np.ndarray]:
    if checkpoint is None:
        return lambda _obs: env.hold_action()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"G6 checkpoint not found: {checkpoint}")
    from scripts.g6_train import decode_action, flat_obs
    from train_mimic.tasks.tracking.rl.g6_ppo import load_checkpoint, single_action

    model = load_checkpoint(checkpoint)

    def policy(obs: dict) -> np.ndarray:
        with torch.no_grad():
            raw = single_action(model, env, torch.as_tensor(flat_obs(obs), dtype=torch.float32))
        return decode_action(env, raw.numpy())

    return policy


class TrainViewer:
    def __init__(
        self,
        env: G6ClimbEnv,
        sampler,
        *,
        port: int = 8012,
        policy: Callable[[dict], np.ndarray] | None = None,
        checkpoint: Path | None = None,
        manual: bool = False,
    ) -> None:
        self.env = env
        self.sampler = sampler
        self.port = int(port)
        self.policy = policy or load_play_policy(env, checkpoint)
        self.checkpoint = checkpoint
        self.manual = manual
        self.hand_commands = np.zeros(2)
        self.server = viser.ViserServer(port=self.port, label="G6 Training Samples")
        self.scene = ViserMujocoScene(
            server=self.server,
            mj_model=self.env.model,
            num_envs=1,
        )
        self.current_handles: list = []
        self.target_handles: list = []
        self.gizmos_enabled = True
        self._dragging_target: int | None = None
        self._drag_offset = np.zeros(3, dtype=np.float64)
        self.pending: list[str] = []
        self.paused = False
        self.step_count = 0
        self.speed_index = SPEED_MULTIPLIERS.index(1.0)
        self.obs = None
        self.last_reward = 0.0
        self.last_info: dict = {}
        self.episode_return = 0.0
        self.last_episode_return: float | None = None
        self.reward_terms = {name: 0.0 for name in REWARD_TERMS}
        self.metric_terms = {name: 0.0 for name in METRIC_TERMS}
        self._status_html = None
        self._pause_button = None
        self._target_caption = None
        self._reward_caption = None
        self._sample_html = None
        self._weight_sliders = []
        self._latch_captions = []
        self._updating_sliders = False
        self._fps_hist: list[float] = []
        self._last_tick = time.perf_counter()
        self.reward_plotter = None
        self.metrics_plotter = None
        self.reward_bars = None
        self._build_gui()

    def _build_gui(self) -> None:
        tabs = self.server.gui.add_tab_group()
        with tabs.add_tab("Controls", icon=viser.Icon.SETTINGS):
            with self.server.gui.add_folder("Info"):
                self._status_html = self.server.gui.add_html("")
            with self.server.gui.add_folder("Simulation"):
                self._pause_button = self.server.gui.add_button(
                    "Pause",
                    icon=viser.Icon.PLAYER_PAUSE,
                )
                step_button = self.server.gui.add_button(
                    "Step",
                    icon=viser.Icon.PLAYER_TRACK_NEXT,
                )
                reset_button = self.server.gui.add_button("Reset Environment")
                speed_buttons = self.server.gui.add_button_group(
                    "Speed",
                    options=["Slower", "1x", "Faster"],
                )

                @self._pause_button.on_click
                def _(_) -> None:
                    self.pending.append("toggle_pause")

                @step_button.on_click
                def _(_) -> None:
                    self.pending.append("step")

                @reset_button.on_click
                def _(_) -> None:
                    self.pending.append("reset")

                @speed_buttons.on_click
                def _(event) -> None:
                    self.pending.append(f"speed:{event.target.value}")

            with self.server.gui.add_folder("Commands"):
                with self.server.gui.add_folder("Body targets"):
                    self._target_caption = self.server.gui.add_markdown("**Target:** —")
                    drag_targets = self.server.gui.add_checkbox(
                        "Drag targets",
                        initial_value=True,
                    )

                    @drag_targets.on_update
                    def _(_event=None) -> None:
                        self.gizmos_enabled = bool(drag_targets.value)

                    for point_name in POINT_NAMES:
                        slider = self.server.gui.add_slider(
                            f"{point_name.replace('_', ' ').capitalize()} weight",
                            min=0.0,
                            max=1.0,
                            step=0.01,
                            initial_value=1.0,
                        )
                        slider.on_update(self._make_weight_callback(len(self._weight_sliders), slider))
                        self._weight_sliders.append(slider)
                with self.server.gui.add_folder("Physical hands"):
                    if self.manual:
                        self.server.gui.add_markdown("Open one hand at a time. Reset restores the launch stance.")
                    else:
                        self.server.gui.add_markdown("The sampler commands the hands. Choose manual mode to operate them.")
                    for _side in ("Left", "Right"):
                        self._latch_captions.append(
                            self.server.gui.add_markdown(_side)
                        )
                        if self.manual:
                            buttons = self.server.gui.add_button_group(_side, options=["Open", "Grip"])

                            @buttons.on_click
                            def _(event, side=_side):
                                self.pending.append(f"hand:{side}:{event.target.value}")
                with self.server.gui.add_folder("Training sample"):
                    self._sample_html = self.server.gui.add_html("<em>Loading...</em>")

            with self.server.gui.add_folder("Scene"):
                self.scene.create_scene_gui(
                    camera_distance=3.0,
                    camera_azimuth=60.0,
                    camera_elevation=-12.0,
                )

        with tabs.add_tab("Visualization", icon=viser.Icon.EYE):
            self.scene.create_overlay_gui()
        with tabs.add_tab("Rewards", icon=viser.Icon.CHART_LINE):
            self.reward_bars = RewardBarPanel(
                self.server,
                list(REWARD_TERMS),
                update_dt=1.0 / 60.0,
            )
            self.reward_plotter = ViserTermPlotter(
                self.server, list(REWARD_TERMS), name="Reward", env_idx=0
            )
        with tabs.add_tab("Metrics", icon=viser.Icon.CHART_BAR):
            self.metrics_plotter = ViserTermPlotter(
                self.server, list(METRIC_TERMS), name="Metric", env_idx=0
            )
        with tabs.add_tab("Groups", icon=viser.Icon.LAYERS_INTERSECT):
            self.scene.create_groups_gui()
        self._sync_pause_button()
        self._update_status_display()

    def _bind_target_drag(self, point_id: int, handle) -> None:
        @handle.on_drag
        async def _(event) -> None:
            if not self.gizmos_enabled:
                return
            if event.phase == "start":
                self._dragging_target = point_id
                self._drag_offset = np.asarray(handle.position, dtype=float) - np.asarray(
                    event.start_position, dtype=float
                )
            display = np.asarray(event.end_position, dtype=float) + self._drag_offset
            handle.position = tuple(float(v) for v in display)
            targets = np.asarray(self.env.targets, dtype=float).copy()
            targets[point_id] = display - self._scene_offset()
            self.env.set_targets(targets, self.env.weights)
            if event.phase == "end":
                self._dragging_target = None
                self.show_current()

    def _make_weight_callback(self, point_id: int, slider):
        def _(_event=None) -> None:
            if self._updating_sliders:
                return
            weights = np.asarray(self.env.weights, dtype=float).copy()
            weights[point_id] = float(slider.value)
            self.env.set_targets(self.env.targets, weights)
            self.show_current()

        return _

    def _scene_offset(self) -> np.ndarray:
        offset = getattr(self.scene, "_scene_offset", None)
        if offset is None:
            return np.zeros(3, dtype=np.float64)
        return np.asarray(offset, dtype=np.float64)

    def _clear(self, handles: list) -> None:
        for handle in handles:
            handle.remove()
        handles.clear()

    def _draw_points(
        self,
        handles: list,
        prefix: str,
        points: np.ndarray,
        *,
        radius: float,
        color,
        opacities=None,
        draggable: bool = False,
    ) -> None:
        offset = self._scene_offset()
        if len(handles) != len(points):
            self._clear(handles)
            for point_id in range(len(points)):
                handle = self.server.scene.add_icosphere(
                    f"{prefix}/{point_id}",
                    radius=radius,
                    color=color,
                    position=(0.0, 0.0, 0.0),
                )
                if draggable:
                    self._bind_target_drag(point_id, handle)
                handles.append(handle)
        for point_id, point in enumerate(points):
            if draggable and self._dragging_target == point_id:
                continue
            handles[point_id].position = tuple(
                float(v) for v in (np.asarray(point, dtype=float) + offset)
            )
            if opacities is not None:
                handles[point_id].opacity = max(float(opacities[point_id]), 0.15)

    def _speed_multiplier(self) -> float:
        return float(SPEED_MULTIPLIERS[self.speed_index])

    def _speed_label(self) -> str:
        return f"{self._speed_multiplier():g}x"

    def _sync_pause_button(self) -> None:
        if self._pause_button is None:
            return
        self._pause_button.label = "Play" if self.paused else "Pause"
        self._pause_button.icon = (
            viser.Icon.PLAYER_PLAY if self.paused else viser.Icon.PLAYER_PAUSE
        )

    def _update_status_display(self) -> None:
        if self._status_html is None:
            return
        fps = float(np.mean(self._fps_hist[-30:])) if self._fps_hist else 0.0
        actual_rt = fps * CONTROL_DT if fps > 0 else 0.0
        rt_display = f"{actual_rt:.2f}x" if actual_rt > 0 else "—"
        self._status_html.content = f"""
      <div style="font-size: 0.85em; line-height: 1.25; padding: 0 1em 0.5em 1em;">
        <strong>Status:</strong> {"Paused" if self.paused else "Running"}<br/>
        <strong>Steps:</strong> {self.step_count}<br/>
        <strong>Speed:</strong> {self._speed_label()}<br/>
        <strong>Target RT:</strong> {self._speed_multiplier():.2f}x<br/>
        <strong>Actual RT:</strong> {rt_display} ({fps:.0f} FPS)
      </div>
      """

    def _sync_command_gui(self) -> None:
        obs = self.env.observe() if self.obs is None else self.obs
        distances = np.linalg.norm(obs["points"] - obs["targets"], axis=1)
        weighted = float(np.sum(self.env.weights * distances))
        swing = None if self.env.last_sample is None else self.env.last_sample.get("swing")
        moving = "none" if swing is None else POINT_NAMES[int(swing)].replace("_", " ")
        weight_lines = "\n\n".join(
            f"**{name.replace('_', ' ')}:** {weight:.2f}"
            for name, weight in zip(POINT_NAMES, self.env.weights)
        )
        if self._target_caption is not None:
            self._target_caption.content = (
                f"**Moving:** {moving}\n\n"
                f"{weight_lines}\n\n"
                f"**Blue:** current points\n\n"
                f"**Orange:** targets, drag in 3D, faded by weight\n\n"
                f"**Weighted distance:** {weighted:.3f} m\n\n"
                f"{episode_reward_caption(self.episode_return, self.last_episode_return)}"
            )
        self._updating_sliders = True
        for slider, weight in zip(self._weight_sliders, self.env.weights):
            if abs(float(slider.value) - float(weight)) > 1e-6:
                slider.value = float(weight)
        self._updating_sliders = False
        for hand_id, side in enumerate(("Left", "Right")):
            grasped = bool(obs["grasp"][hand_id])
            request = "Grip" if obs["grip_request"][hand_id] > 0 else "Open"
            loaded = bool(obs["loaded"][hand_id])
            contact = "grasped" if grasped else "no grasp"
            load = "loaded" if loaded else "unloaded"
            self._latch_captions[hand_id].content = f"**{side}** · {request} requested · {contact} · {load}"
        if self._sample_html is not None:
            sample = self.env.last_sample or {}
            dist = self.sampler.distribution() if self.sampler else {"streams": {}, "draws": 0}
            streams = dist["streams"]
            policy_name = (
                self.checkpoint.name
                if self.checkpoint is not None and self.checkpoint.is_file()
                else "hold"
            )
            interval = ""
            if sample.get("stream") == "demo":
                interval = (f"Reference: {sample['start_s']:.2f} → {sample['end_s']:.2f} s "
                            f"({sample['horizon_s']:.2f} s)<br/>")
                if sample["event_phase"]:
                    interval += f"Grip transition: {sample['event_phase']}<br/>"
            if sample.get("mirrored"):
                interval += "Mirrored left/right<br/>"
            self._sample_html.content = (
                f"<strong>stream:</strong> {sample.get('family', sample.get('stream', 'launch'))}<br/>"
                f"<strong>sample:</strong> {sample.get('name', 'launch')}<br/>"
                f"Episode {self.env.time_s:.2f} / {self.env.episode_length_s:.2f} s<br/>"
                f"{interval}supports: {self.env.support_rungs}<br/>"
                f"grip: {tuple(self.env.grip.request.values())}<br/>"
                f"policy: {policy_name}<br/>"
                f"draws: {dist['draws']} "
                f"(random {streams.get('random', 0)}, demo {streams.get('demo', 0)})"
            )

    def show_current(self, extra: str = "") -> None:
        del extra
        self.scene.update_from_mjdata(self.env.data)
        obs = self.env.observe()
        self.obs = obs
        self._draw_points(
            self.current_handles,
            "/debug/body_points",
            obs["points"],
            radius=0.03,
            color=CURRENT_COLOR,
        )
        self._draw_points(
            self.target_handles,
            "/debug/body_targets",
            obs["targets"],
            radius=0.045,
            color=TARGET_COLOR,
            opacities=obs["weights"],
            draggable=True,
        )
        self._sync_command_gui()
        self._update_status_display()

    def _record_step(self, obs: dict, reward: float, info: dict) -> None:
        distances = np.linalg.norm(obs["points"] - obs["targets"], axis=1)
        weighted = float(np.sum(self.env.weights * distances))
        sample = self.env.last_sample or {}
        if sample.get("stream") == "demo":
            moving = np.any(sample["support_sequence"] <= 0, axis=0)
        else:
            moving = np.arange(4) == sample.get("swing")
        swing = int(moving.argmax()) if moving.sum() == 1 else -1
        stance = distances[:4][~moving]
        ground = 1.0 if info.get("ground_contact") else 0.0
        self.reward_terms = {**info["reward_terms"], "total": float(reward)}
        self.metric_terms = {
            "distance": weighted,
            "active_point": float(swing),
            "swing_error": float(distances[:4][moving].mean()) if moving.any() else 0.,
            "stance_error": float(stance.mean()) if stance.size else 0.,
            "ground_contact": ground,
            "capture": float(np.sum(obs["grasp"][:2])),
            "release_cause": float(info.get("release_cause", 0.0)),
        }
        terms_r = [(name, np.asarray([value])) for name, value in self.reward_terms.items()]
        terms_m = [(name, np.asarray([value])) for name, value in self.metric_terms.items()]
        if self.reward_plotter is not None:
            self.reward_plotter.update(terms_r)
        if self.reward_bars is not None:
            self.reward_bars.update(terms_r)
        if self.metrics_plotter is not None:
            self.metrics_plotter.update(terms_m)

    def reset_sample(self) -> dict:
        if self.episode_return != 0.0 or self.step_count:
            self.last_episode_return = self.episode_return
        self.hand_commands[:] = 0
        self.obs = self.env.reset() if self.manual else self.env.reset(sample=self.sampler.sample())
        self.episode_return = 0.0
        self.last_reward = 0.0
        self.last_info = {}
        if self.reward_plotter is not None:
            self.reward_plotter.clear_histories()
        if self.metrics_plotter is not None:
            self.metrics_plotter.clear_histories()
        if self.reward_bars is not None:
            self.reward_bars.clear_histories()
        self.show_current()
        return self.obs

    def step_once(self) -> None:
        if self.obs is None:
            self.obs = self.env.observe()
        action = self.policy(self.obs)
        if self.manual:
            action[29:] = self.hand_commands
            self.hand_commands[:] = 0
        self.obs, reward, done, info = self.env.step(action)
        self.last_reward = float(reward)
        self.last_info = info
        self.episode_return += float(reward)
        self.step_count += 1
        self._record_step(self.obs, reward, info)
        if done:
            self.reset_sample()
        else:
            self.show_current()

    def apply_pending(self) -> None:
        while self.pending:
            action = self.pending.pop(0)
            if action == "toggle_pause":
                self.paused = not self.paused
                self._sync_pause_button()
            elif action == "step":
                self.paused = True
                self._sync_pause_button()
                self.step_once()
            elif action == "reset":
                self.reset_sample()
            elif action.startswith("hand:") and self.manual:
                _, side, request = action.split(":")
                self.hand_commands[int(side == "Right")] = -1 if request == "Open" else 1
                if self.paused:
                    self.step_once()
            elif action.startswith("speed:"):
                choice = action.split(":", 1)[1]
                if choice == "Slower" and self.speed_index > 0:
                    self.speed_index -= 1
                elif choice == "Faster" and self.speed_index < len(SPEED_MULTIPLIERS) - 1:
                    self.speed_index += 1
                elif choice == "1x":
                    self.speed_index = SPEED_MULTIPLIERS.index(1.0)
        self._update_status_display()

    def run_idle(self) -> None:
        print(f"G6 training viewer: http://localhost:{self.port}", flush=True)
        budget = 0.0
        last = time.perf_counter()
        last_step = last
        while True:
            now = time.perf_counter()
            dt = now - last
            last = now
            self.apply_pending()
            if not self.paused:
                budget += dt * self._speed_multiplier()
                stepped = 0
                while budget >= CONTROL_DT and stepped < 4:
                    self.step_once()
                    budget -= CONTROL_DT
                    stepped += 1
                    step_now = time.perf_counter()
                    self._fps_hist.append(1.0 / max(step_now - last_step, 1e-6))
                    last_step = step_now
                if budget > CONTROL_DT * 4:
                    budget = 0.0
            elif now - getattr(self, "_last_paused_draw", 0.0) >= 0.1:
                self.show_current()
                self._last_paused_draw = now
            time.sleep(0.005)


def play_policy(
    env: G6ClimbEnv,
    sampler,
    policy: Callable[[dict], np.ndarray],
    viewer: TrainViewer | None,
    *,
    steps: int,
    realtime: bool = True,
) -> dict:
    obs = env.reset(sample=sampler.sample())
    if viewer is not None:
        viewer.policy = policy
        viewer.obs = obs
        viewer.show_current("playing policy")
    returns = 0.0
    resets = 0
    for step in range(steps):
        start = time.monotonic()
        if viewer is not None:
            viewer.apply_pending()
        action = policy(obs)
        obs, reward, done, _info = env.step(action)
        returns += reward
        if viewer is not None:
            viewer.obs = obs
            viewer.last_reward = float(reward)
            viewer.last_info = _info
            viewer.episode_return += float(reward)
            viewer.step_count += 1
            viewer._record_step(obs, reward, _info)
            viewer.show_current(f"play step {step + 1}/{steps}")
        if done:
            resets += 1
            obs = env.reset(sample=sampler.sample())
            if viewer is not None:
                viewer.obs = obs
                viewer.episode_return = 0.0
                viewer.show_current(f"reset after step {step + 1}")
        if realtime:
            time.sleep(max(0.0, CONTROL_DT - (time.monotonic() - start)))
    return {"steps": steps, "return": returns, "resets": resets}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--seed", type=int, default=42)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--checkpoint", type=Path)
    modes.add_argument("--manual", action="store_true", help="Hold the native stance and operate each hand")
    parser.add_argument("--ladder_phase", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.ladder_phase:
        print("Ignoring --ladder_phase. Physical G6 uses the training sampler.")
    checkpoint = None if args.manual else args.checkpoint or DEFAULT_CHECKPOINT
    env = G6ClimbEnv(episode_length_s=3600.0 if args.manual else EPISODE_SECONDS)
    sampler = None if args.manual else load_training_sampler(seed=args.seed)
    if checkpoint and checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        infos = state.get("infos") or {}
        if infos.get("mix"):
            sampler.enable_curriculum(infos["mix"], infos["curriculum_updates"])
    viewer = TrainViewer(env, sampler, port=args.port, checkpoint=checkpoint, manual=args.manual)
    viewer.reset_sample()
    viewer.run_idle()


if __name__ == "__main__":
    main()
