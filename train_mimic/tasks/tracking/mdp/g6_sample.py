"""Training sample distribution for the physical G6 controller.

The starting mix is 60% random commands on verified resets and 40%
native demonstration windows. Rejected inventory poses are never drawn.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.g1_o6_ascent_physics import assigned_rungs
from train_mimic.tasks.tracking.mdp.body_targets import TARGET_BALL_RADIUS_M
from train_mimic.tasks.tracking.mdp.g6_controller import CONTROL_DT, load_static_poses
from train_mimic.tasks.tracking.mdp.g6_windows import DEFAULT_WINDOWS, ROOT, load_native_windows

RANDOM_FRACTION = 0.60
GRIP_EVENT_FRACTION = 0.25
DEMO_TARGET_STD_M = 0.005
# Inclusive frame deltas at 50 Hz. The final bin includes exactly 3 seconds.
HORIZONS = ((5, 12), (13, 24), (25, 49), (50, 99), (100, 150))
HORIZON_PROBS = (0.20, 0.25, 0.30, 0.20, 0.05)
HAND_PHASES = {f"{side}_hand_{stage}" for side in ("left", "right")
               for stage in ("release", "retreat", "approach", "close")}

POINT_NAMES = ("left_hand", "right_hand", "left_foot", "right_foot", "head")
NUM_LIMB_POINTS = 4


def _opposite(name):
    if name.startswith("left_"):
        return name.replace("left_", "right_", 1).replace("_lh_", "_rh_")
    if name.startswith("right_"):
        return name.replace("right_", "left_", 1).replace("_rh_", "_lh_")
    return name


def _mirror_state(windows, manifest):
    """Reflect G6 across y=0. O6 joint axes already encode handedness."""
    result = dict(windows)
    # Linear vectors reflect in y. Angular vectors and the vector part of a
    # wxyz quaternion are axial, so x and z change sign instead.
    for key, root_signs in (("qpos", [1, -1, 1, 1, -1, 1, -1]),
                            ("qvel", [1, -1, 1, -1, 1, -1]), ("ctrl", [])):
        names = manifest["actuator_names"] if key == "ctrl" else manifest["joint_names"][1:]
        columns = list(range(len(root_signs)))
        signs = list(root_signs)
        for name in names:
            columns.append(len(root_signs) + names.index(_opposite(name)))
            signs.append(-1 if name.endswith(("_roll_joint", "_yaw_joint")) else 1)
        result[key] = windows[key][:, columns] * np.asarray(signs)
    return result


def mirror_poses(poses):
    """Reflect the named reset bank once using the recording's joint order."""
    manifest = json.loads((ROOT / "docs/g1_o6/one_rung_ascent/manifest.json").read_text())
    names = manifest["joint_names"][1:]
    state = _mirror_state({
        "qpos": np.array([[*p["root_pos"], *p["root_rot"],
                           *(p["joint_pos"][name] for name in names)] for p in poses]),
        "qvel": np.array([p["qvel"] for p in poses]),
        "ctrl": np.array([p["ctrl"] for p in poses]),
    }, manifest)
    result = []
    for i, pose in enumerate(poses):
        q = state["qpos"][i].tolist()
        mirrored = dict(pose, root_pos=q[:3], root_rot=q[3:7],
                        joint_pos=dict(zip(names, q[7:])),
                        qvel=state["qvel"][i].tolist(), ctrl=state["ctrl"][i].tolist(),
                        latched=list(reversed(pose.get("latched", (True, True)))))
        for key in ("actual_rungs_1based", "candidate_rungs_1based"):
            if key in pose:
                mirrored[key] = [pose[key][j] for j in (1, 0, 3, 2)]
        result.append(mirrored)
    return result


def mirror_recording(windows):
    manifest = json.loads((ROOT / "docs/g1_o6/one_rung_ascent/manifest.json").read_text())
    result = _mirror_state(windows, manifest)
    result["support"] = windows["support"][:, [1, 0, 3, 2]]
    for key in ("grip", "grip_events"):
        result[key] = windows[key][:, [1, 0]]
    result["phase"] = np.array([_opposite(phase) for phase in windows["phase"]])
    return result


def _normalize_support(values) -> tuple[int, int, int, int]:
    rungs = []
    for value in values:
        rung = int(value)
        rungs.append(-1 if rung <= 0 else rung)
    return tuple(rungs)  # type: ignore[return-value]


def sample_ball_offset(rng: np.random.Generator, radius: float) -> np.ndarray:
    direction = rng.normal(size=3)
    direction = direction / max(float(np.linalg.norm(direction)), 1.0e-8)
    unit = float(rng.random())
    return direction * (radius * unit ** (1.0 / 3.0))


def sample_point_weights(rng: np.random.Generator) -> tuple[np.ndarray, int]:
    weights = np.empty(5, dtype=np.float64)
    weights[:NUM_LIMB_POINTS] = 0.75 + 0.25 * rng.random(NUM_LIMB_POINTS)
    swing = int(rng.integers(0, NUM_LIMB_POINTS))
    if float(rng.random()) < 0.5:
        weights[swing] = 0.05 + 0.70 * float(rng.random())
    draw = float(rng.random())
    if draw < 0.70:
        weights[4] = 0.05 + 0.30 * float(rng.random())
    elif draw < 0.95:
        weights[4] = 0.35 + 0.65 * float(rng.random())
    else:
        weights[4] = 0.0
    return np.clip(weights, 0.0, 1.0), swing


def demo_schedule(windows):
    """Decode the entire recording before slicing, including mid-profile resets."""
    grip = np.asarray(windows["grip"])
    intent = np.ones_like(grip)
    modes = np.full(grip.shape, "hold", dtype="<U8")
    progress = np.zeros_like(grip, dtype=int)
    rungs = []
    limbs = ("left_hand", "right_hand", "left_foot", "right_foot")
    for t, phase in enumerate(windows["phase"]):
        stage = str(phase).split("_")[-1]
        moving = next((i for i, limb in enumerate(limbs) if phase.startswith(limb)), -1)
        rungs.append(assigned_rungs(windows["support"][t], moving, stage))
        intent[t] = np.where(grip[t] == 0, intent[t-1], grip[t])
        for h in range(2):
            if grip[t, h] < 0:
                modes[t, h] = "approach" if moving == h and stage == "approach" else "open"
            elif grip[t, h] > 0:
                modes[t, h] = "close"
            if t and modes[t, h] == modes[t-1, h]:
                progress[t, h] = progress[t-1, h] + 1
    return intent, modes, progress, np.asarray(rungs)


class G6TrainSampler:
    """Draw the same reset and command mix that G6 training uses."""

    def __init__(
        self,
        *,
        static_poses: list[dict] | None = None,
        windows: dict[str, np.ndarray] | None = None,
        seed: int = 42,
        random_fraction: float = RANDOM_FRACTION,
        ball_radius: float = TARGET_BALL_RADIUS_M,
        grip_event_fraction: float = GRIP_EVENT_FRACTION,
        mirror_probability: float = 0.5,
        demo_target_std_m: float = DEMO_TARGET_STD_M,
    ) -> None:
        if not 0.0 <= random_fraction <= 1.0:
            raise ValueError(f"random_fraction must be in [0, 1], got {random_fraction}")
        self.static_poses = list(static_poses) if static_poses is not None else load_static_poses()
        if not self.static_poses:
            raise FileNotFoundError("G6 static reset pool is empty")
        self.windows = windows if windows is not None else load_native_windows(DEFAULT_WINDOWS)
        if not 0 <= grip_event_fraction <= 1:
            raise ValueError("grip_event_fraction must be in [0, 1]")
        self.grip_event_fraction = grip_event_fraction
        times = self.windows["time"]
        if len(times) <= HORIZONS[-1][1] or not np.allclose(np.diff(times), CONTROL_DT):
            raise ValueError("Expected a 50 Hz trajectory spanning at least 3 seconds")
        phases = self.windows["phase"]
        self.events = np.array([i for i in range(1, len(phases) - 1)
                                if phases[i] != phases[i-1] and phases[i] in HAND_PHASES])
        self.horizons = Counter()
        self.event_draws = 0
        self.intent, self.modes, self.progress, self.rungs = demo_schedule(self.windows)
        if not 0 <= mirror_probability <= 1:
            raise ValueError("mirror_probability must be in [0, 1]")
        self.mirror_probability = mirror_probability
        self.mirrored_draws = 0
        # Independent stream preserves the same start, duration and event draws
        # when comparing mirrored and original episodes under the same seed.
        if not np.isfinite(demo_target_std_m) or demo_target_std_m < 0:
            raise ValueError("demo_target_std_m must be finite and nonnegative")
        self.demo_target_std_m = float(demo_target_std_m)
        mirror_seed, noise_seed, pose_seed = np.random.SeedSequence(seed).spawn(3)
        self.pose_mirror_rng = np.random.default_rng(pose_seed)
        self.mirrored_random_draws = 0
        self.reflected_poses = mirror_poses(self.static_poses)
        self.mirror_rng = np.random.default_rng(mirror_seed)
        self.noise_rng = np.random.default_rng(noise_seed)
        self.reflected = mirror_recording(self.windows)
        self.reflected_schedule = demo_schedule(self.reflected)
        self.rng = np.random.default_rng(seed)
        self.random_fraction = float(random_fraction)
        self.ball_radius = float(ball_radius)
        self.streams = Counter()
        self.names = Counter()
        self.families = Counter()
        self.curriculum = None
        self.bank = None
        self.transfer_events = np.flatnonzero(np.any(np.diff(self.windows["support"], axis=0), axis=1)) + 1

    def enable_curriculum(self, mix, elapsed=0):
        from .g6_curriculum import Curriculum
        self.curriculum = Curriculum(self, mix, elapsed)

    def sample(self) -> dict:
        sample = self.bank.draw() if self.bank else None
        if sample is None:
            if self.curriculum is not None:
                sample = self.curriculum.draw()
            elif float(self.rng.random()) < self.random_fraction:
                sample = self._sample_random()
            else:
                sample = self._sample_demo()
        self.families[sample.get("family", sample["stream"])] += 1
        self.streams[sample["stream"]] += 1
        self.names[sample["name"]] += 1
        return sample

    def _sample_random(self) -> dict:
        index = int(self.rng.integers(0, len(self.static_poses)))
        pose = self.static_poses[index]
        weights, swing = sample_point_weights(self.rng)
        latched = [bool(v) for v in pose.get("latched", (True, True))]
        if swing < 2 and latched[swing]:
            eligible = [2, 3] + [i for i in (0, 1) if not latched[i]]
            replacement = int(self.rng.choice(eligible))
            weights[[swing, replacement]] = weights[[replacement, swing]]
            swing = replacement
        # Choose the eligible limb before reflection so paired seeds give
        # exactly mirrored commands, even for a single free hand.
        offset = sample_ball_offset(self.rng, self.ball_radius)
        mirrored = bool(self.pose_mirror_rng.random() < self.mirror_probability)
        if mirrored:
            self.mirrored_random_draws += 1
            pose = self.reflected_poses[index]
            latched.reverse()
            swing = (1, 0, 3, 2)[swing]
            weights = weights[[1, 0, 3, 2, 4]]
            offset[1] *= -1
        return {
            "stream": "random",
            "mirrored": mirrored,
            "name": str(pose.get("name") or pose.get("source")),
            "source": pose.get("source"),
            "pose": pose,
            "support": _normalize_support(pose["actual_rungs_1based"]),
            "latched": latched,
            "grip": [1.0 if flag else -1.0 for flag in latched],
            "weights": weights,
            "swing": swing,
            "offset": offset,
            "qpos": None,
            "qvel": None,
            "ctrl": np.asarray(pose["ctrl"], dtype=np.float64),
        }

    def _sample_demo(self) -> dict:
        # Sample elapsed steps first so end-of-recording truncation cannot
        # concentrate probability in the short bins. Both endpoints are included.
        lo, hi = HORIZONS[self.rng.choice(len(HORIZONS), p=HORIZON_PROBS)]
        steps = int(self.rng.integers(lo, hi + 1))
        times = self.windows["time"]
        latest = len(times) - 1 - steps
        event = None
        if self.events.size and self.rng.random() < self.grip_event_fraction:
            event = int(self.rng.choice(self.events))
            # Include at least one physics command before and after the edge.
            start = int(self.rng.integers(max(0, event - steps + 1), min(latest, event - 1) + 1))
            self.event_draws += 1
        else:
            start = int(self.rng.integers(latest + 1))
        end = start + steps
        self.horizons[f"{lo}-{hi} steps"] += 1
        mirrored = bool(self.mirror_rng.random() < self.mirror_probability)
        # Draw once per episode in the original world frame, then mirror the
        # displacement together with its point. Keep the trajectory intact.
        noise = self.noise_rng.normal(0.0, self.demo_target_std_m, (5, 3))
        return self.window(start, end, mirrored, noise, event)

    def window(self, start, end, mirrored=False, noise=None, event=None):
        if not 0 <= start < end < len(self.intent):
            raise ValueError("Invalid demonstration interval")
        times = self.windows["time"]
        steps = end - start
        if noise is None:
            noise = np.zeros((5, 3))
        if mirrored:
            noise = noise[[1, 0, 3, 2, 4]] * [1, -1, 1]
            self.mirrored_draws += 1
            windows = self.reflected
            intent, modes, progress, rungs = self.reflected_schedule
        else:
            windows = self.windows
            intent, modes, progress, rungs = self.intent, self.modes, self.progress, self.rungs
        grip = intent[start]
        phase = windows["phase"][start]
        return {
            "stream": "demo",
            "mirrored": mirrored,
            "target_noise": noise,
            "support_sequence": windows["support"][start:end+1],
            "rung_sequence": rungs[start:end+1],
            "mode_sequence": modes[start:end+1],
            "progress_sequence": progress[start:end+1],
            "name": f"window_{start}_{end}_{phase}",
            "source": "native_windows",
            "pose": None,
            "support": _normalize_support(windows["support"][start]),
            "latched": [bool(v > 0) for v in windows["support"][start][:2]],
            "grip": [float(grip[0]), float(grip[1])],
            "weights": np.ones(5, dtype=np.float64),
            "swing": None,
            "offset": np.zeros(3, dtype=np.float64),
            "qpos": np.asarray(windows["qpos"][start], dtype=np.float64),
            "qvel": np.asarray(windows["qvel"][start], dtype=np.float64),
            "ctrl": np.asarray(windows["ctrl"][start], dtype=np.float64),
            "end_qpos": np.asarray(windows["qpos"][end], dtype=np.float64),
            "end_qvel": np.asarray(windows["qvel"][end], dtype=np.float64),
            "start_s": float(times[start]),
            "end_s": float(times[end]),
            "horizon_s": steps * CONTROL_DT,
            "event_frame": event,
            "event_phase": str(windows["phase"][event]) if event is not None else None,
            "window_start": start,
            "window_end": end,
        }

    def distribution(self) -> dict:
        streams, names = self.streams, self.names
        total = sum(streams.values())
        return {
            "draws": total,
            "families": dict(self.families),
            "mix": self.curriculum.mix if self.curriculum else None,
            "random_fraction_target": self.random_fraction,
            "streams": dict(streams),
            "stream_share": {key: value / total for key, value in streams.items()},
            "names": dict(names),
            "static_pool": [str(pose.get("name") or pose.get("source")) for pose in self.static_poses],
            "demo_start_frames": len(self.intent) - HORIZONS[0][0],
            "demo_horizons": dict(self.horizons),
            "grip_event_fraction_target": self.grip_event_fraction,
            "grip_event_draws": self.event_draws,
            "demo_target_std_m": self.demo_target_std_m,
            "random_mirror_probability": self.mirror_probability,
            "mirrored_random_draws": self.mirrored_random_draws,
            "demo_mirror_probability": self.mirror_probability,
            "mirrored_demo_draws": self.mirrored_draws,
        }


def load_training_sampler(**kwargs) -> G6TrainSampler:
    windows_path = Path(kwargs.pop("windows_path", DEFAULT_WINDOWS))
    windows = kwargs.pop("windows", None)
    if windows is None:
        windows = load_native_windows(windows_path)
    return G6TrainSampler(windows=windows, **kwargs)
