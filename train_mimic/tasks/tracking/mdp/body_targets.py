"""Track five body points with continuous penalty weights.

One limb target moves inside a ball. The other points stay where they were
measured, and the head weight is a soft tether. A hand the sampled pose
marks as latched starts welded to the rung. Opening that weld, by the grip
action or by the weld force, pays a penalty until the next reset.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Sequence

import mujoco
import numpy as np
import torch

from mjlab.managers import CommandTerm, CommandTermCfg

from .ascent_pairs import AscentPairs
from .ladder import (
    GRIP_TRAVEL_S,
    WELD_FORCE_LIMIT_N,
    _matrix_to_quaternion,
    _torch_view,
    episode_reward_caption,
    grip_latch_caption,
    install_episode_sum_reward_logs,
    weld_translational_force,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from train_mimic.tasks.tracking.config.ladder_init import LadderPose


POINT_NAMES = ("left_hand", "right_hand", "left_foot", "right_foot", "head")
SITE_NAMES = (
    "left_grip_site",
    "right_grip_site",
    "left_foot",
    "right_foot",
    "head_site",
)
# The head mesh is fixed on the torso. This is the site-frame offset of its center.
HEAD_SITE_OFFSET = (0.0, 0.0, 0.43)

TARGET_BALL_RADIUS_M = 0.25
# Per second, before the reward manager multiplies by the control step.
# The cap is one meter of weighted error, so a fresh target is still worth a
# positive rate and a drift of one meter of weighted error stays positive.
TARGET_ALIVE_RATE = 1.25
TARGET_DISTANCE_CAP_M = 1.0
TARGET_GAIN_SCALE = 2.0
# Per second, for each hand the sampled pose welded that is now open.
# The manager multiplies by the control step.
LATCH_BREAK_RATE = 1.0
# World-space bar drawn above each grip. It grows along +y from its left end.
LATCH_BAR_LENGTH_M = 0.10
LATCH_BAR_ABOVE_M = 0.10
# The first four sites are the limbs. The head is a tether, not a swing point.
NUM_LIMB_POINTS = 4
COMMAND_DIM = 35
PRIVILEGED_DIM = 6


def sample_ball_offsets(
    count: int,
    radius: float,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Volume-uniform offsets inside a ball. Shape ``(count, 3)``."""

    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    if radius <= 0.0:
        raise ValueError(f"radius must be > 0, got {radius}")
    direction = torch.randn(
        count, 3, generator=generator, device=device, dtype=dtype
    )
    direction = direction / torch.linalg.vector_norm(
        direction, dim=-1, keepdim=True
    ).clamp_min(1.0e-8)
    unit = torch.rand(count, 1, generator=generator, device=device, dtype=dtype)
    return direction * (radius * unit.pow(1.0 / 3.0))


def sample_active_indices(
    count: int,
    num_points: int,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """One point index per environment."""

    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    if num_points <= 0:
        raise ValueError(f"num_points must be > 0, got {num_points}")
    return torch.randint(
        0, num_points, (count,), generator=generator, device=device
    )


def assign_targets(
    points: torch.Tensor,
    active: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Copy ``points`` and move the active point by ``offsets``.

    ``points`` has shape ``(E, P, 3)``. ``active`` has shape ``(E,)``.
    ``offsets`` has shape ``(E, 3)``.
    """

    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"points must have shape (E, P, 3), got {tuple(points.shape)}")
    targets = points.clone()
    if points.shape[0] == 0:
        return targets
    env_ids = torch.arange(points.shape[0], device=points.device)
    targets[env_ids, active] = points[env_ids, active] + offsets
    return targets


def point_distance_sum(points: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Sum of Euclidean distances. Shape ``(E,)``."""

    return torch.linalg.vector_norm(points - targets, dim=-1).sum(dim=-1)


def weighted_distance_sum(
    distances: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """``sum_i w_i d_i``. ``distances`` and ``weights`` have shape ``(E, 5)``."""

    return (distances * weights).sum(dim=-1)


def sample_point_weights(
    count: int,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Anchor-biased weights and the limb that receives the ball offset.

    Limb weights start in ``[0.75, 1]``. Half of the rows soften the swing
    limb into ``[0.05, 0.75]``. The head is usually a soft tether, and is
    exactly ``0`` on 5% of rows. Returns ``(weights, swing)`` with shapes
    ``(count, 5)`` and ``(count,)``. ``swing`` is in ``0..3``.
    """

    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    weights = torch.empty(count, 5, device=device, dtype=dtype)
    swing = torch.empty(count, dtype=torch.long, device=device)
    if count == 0:
        return weights, swing
    weights[:, :NUM_LIMB_POINTS] = 0.75 + 0.25 * torch.rand(
        count, NUM_LIMB_POINTS, generator=generator, device=device, dtype=dtype
    )
    swing = torch.randint(0, NUM_LIMB_POINTS, (count,), generator=generator, device=device)
    soften = torch.rand(count, generator=generator, device=device) < 0.5
    soft = 0.05 + 0.70 * torch.rand(
        count, generator=generator, device=device, dtype=dtype
    )
    if bool(soften.any()):
        weights[soften, swing[soften]] = soft[soften]
    draw = torch.rand(count, generator=generator, device=device)
    low = 0.05 + 0.30 * torch.rand(
        count, generator=generator, device=device, dtype=dtype
    )
    high = 0.35 + 0.65 * torch.rand(
        count, generator=generator, device=device, dtype=dtype
    )
    head = torch.where(
        draw < 0.70,
        low,
        torch.where(draw < 0.95, high, torch.zeros(count, device=device, dtype=dtype)),
    )
    weights[:, 4] = head
    return weights.clamp(0.0, 1.0), swing


def point_gain_valid(
    stored_valid: torch.Tensor, previous_weights: torch.Tensor
) -> torch.Tensor:
    """A point pays gain only after a weighted step with the same target."""

    return stored_valid & (previous_weights > 0.0)


def pack_body_target_command(
    weights: torch.Tensor,
    points_torso: torch.Tensor,
    targets_torso: torch.Tensor,
) -> torch.Tensor:
    """35D command. A zero weight copies the measured point and zeros its error."""

    if weights.shape[-1] != 5 or points_torso.shape[-2:] != (5, 3):
        raise ValueError(
            "expected weights (E, 5) and torso points (E, 5, 3), got "
            f"{tuple(weights.shape)} and {tuple(points_torso.shape)}"
        )
    if targets_torso.shape != points_torso.shape:
        raise ValueError(
            "targets_torso and points_torso must match, got "
            f"{tuple(targets_torso.shape)} and {tuple(points_torso.shape)}"
        )
    free = weights == 0.0
    targets = torch.where(free.unsqueeze(-1), points_torso, targets_torso)
    errors = torch.where(
        free.unsqueeze(-1),
        torch.zeros_like(points_torso),
        targets_torso - points_torso,
    )
    flat = weights.shape[0]
    return torch.cat(
        (weights, targets.reshape(flat, -1), errors.reshape(flat, -1)),
        dim=-1,
    )


def pack_privileged(distances: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Five raw distances and the weighted sum. Shape ``(E, 6)``."""

    weighted = weighted_distance_sum(distances, weights).unsqueeze(-1)
    return torch.cat((distances, weighted), dim=-1)


def target_position_rate(
    distance: torch.Tensor,
    on_ground: torch.Tensor,
    *,
    alive: float = TARGET_ALIVE_RATE,
    cap: float = TARGET_DISTANCE_CAP_M,
) -> torch.Tensor:
    """``alive - min(distance, cap)`` per second, and 0 on ground contact."""

    rate = alive - distance.clamp(max=cap)
    return torch.where(on_ground, torch.zeros_like(rate), rate)


def target_gain_rate(
    previous: torch.Tensor,
    current: torch.Tensor,
    *,
    weights: torch.Tensor,
    valid: torch.Tensor,
    on_ground: torch.Tensor,
    dt: float,
    scale: float = TARGET_GAIN_SCALE,
) -> torch.Tensor:
    """Per-second rate for ``scale * sum_i w_i * valid_i * (previous_i - current_i)``.

    ``previous`` and ``current`` are per-point distances. Weight sits outside
    the difference, so a new weight on a stationary body pays 0. An invalid
    point pays 0. Ground contact pays 0.
    """

    if previous.shape != current.shape or weights.shape != previous.shape:
        raise ValueError(
            "previous, current, and weights must match, got "
            f"{tuple(previous.shape)}, {tuple(current.shape)}, {tuple(weights.shape)}"
        )
    safe_dt = max(float(dt), 1.0e-8)
    delta = (previous - current) * weights * valid.to(dtype=weights.dtype)
    rate = scale * delta.sum(dim=-1) / safe_dt
    return torch.where(on_ground.reshape(rate.shape), torch.zeros_like(rate), rate)


def joint_targets_from_patterns(
    joint_names: Sequence[str],
    patterns: Mapping[str, float],
) -> list[float]:
    """Expand regex joint targets. Unmatched joints stay at 0."""

    compiled = [(re.compile(pattern), value) for pattern, value in patterns.items()]
    values = [0.0] * len(joint_names)
    for index, name in enumerate(joint_names):
        short = name.rsplit("/", 1)[-1]
        for regex, value in compiled:
            if regex.fullmatch(short):
                values[index] = float(value)
    return values


def _as_rotation_matrix(value: torch.Tensor) -> torch.Tensor:
    if value.shape[-2:] == (3, 3):
        return value
    if value.shape[-1] == 9:
        return value.reshape(*value.shape[:-1], 3, 3)
    raise RuntimeError(f"Unexpected rotation shape: {tuple(value.shape)}")


class BodyPointTargetCommand(CommandTerm):
    """Sample a keyframe pose, then weighted targets for five body points.

    One limb target moves inside the ball. The other targets stay on the
    points measured after that pose is written. Targets and weights stay
    fixed until the next reset.
    With latches enabled, a hand the sampled pose marks as latched is welded
    after the reset forward. A grip command of -1 opens that weld in one
    second. A weld whose translational force exceeds 100 N opens on its own.
    Either break keeps paying until the next reset. A pose that leaves a
    hand free never welds it.
    """

    cfg: BodyPointTargetCommandCfg

    def __init__(self, cfg: BodyPointTargetCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        if len(cfg.weld_names) != 2 or len(cfg.anchor_body_names) != 2:
            raise ValueError("weld_names and anchor_body_names must name both hands")
        if len(cfg.site_names) != len(cfg.point_names):
            raise ValueError("site_names and point_names must have the same length")
        if len(cfg.site_names) == 0:
            raise ValueError("site_names must contain the tracked points")
        if cfg.target_ball_radius <= 0.0:
            raise ValueError("target_ball_radius must be > 0")
        if not cfg.pose_bank:
            raise ValueError("pose_bank must contain at least one pose")
        if not cfg.rung_site_names:
            raise ValueError("rung_site_names must contain the ladder rungs")

        self.robot = env.scene[cfg.entity_name]
        self.latches_enabled = bool(cfg.latches_enabled)
        self.pose_bank = tuple(cfg.pose_bank)
        self._ascent = None
        if cfg.ascent_pairs:
            self._ascent = AscentPairs(
                cfg.ascent_pairs, self.pose_bank, self.num_envs, self.device,
                cfg.ascent_fraction, cfg.ascent_noise,
            )
        model = env.sim.mj_model
        self._site_ids = torch.tensor(
            [self._required_id(mujoco.mjtObj.mjOBJ_SITE, name) for name in cfg.site_names],
            dtype=torch.long,
            device=self.device,
        )
        self._rung_site_ids = torch.tensor(
            [
                self._required_id(mujoco.mjtObj.mjOBJ_SITE, name)
                for name in cfg.rung_site_names
            ],
            dtype=torch.long,
            device=self.device,
        )
        capsule_type = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        half_lengths: list[float] = []
        for name, site_id in zip(cfg.rung_site_names, self._rung_site_ids.tolist()):
            if int(model.site_type[site_id]) != capsule_type:
                raise ValueError(f'Rung site {name!r} must have type="capsule"')
            half_length = float(model.site_size[site_id, 1])
            if half_length <= 0.0:
                raise ValueError(f"Rung site {name!r} has zero capsule length")
            half_lengths.append(half_length)
        self._rung_half_lengths = torch.tensor(
            half_lengths, dtype=torch.float32, device=self.device
        )
        self._torso_body_id = self._required_id(
            mujoco.mjtObj.mjOBJ_BODY, cfg.torso_body_name
        )
        self._weld_ids = torch.tensor(
            [
                self._required_id(mujoco.mjtObj.mjOBJ_EQUALITY, name)
                for name in cfg.weld_names if self.latches_enabled
            ],
            dtype=torch.long,
            device=self.device,
        )
        self._hand_site_ids = torch.tensor(
            [
                self._required_id(mujoco.mjtObj.mjOBJ_SITE, name)
                for name in cfg.site_names[:2]
            ],
            dtype=torch.long,
            device=self.device,
        )
        anchor_mocap_ids: list[int] = []
        if self.latches_enabled:
            for body_name in cfg.anchor_body_names:
                body_id = self._required_id(mujoco.mjtObj.mjOBJ_BODY, body_name)
                mocap_id = int(model.body_mocapid[body_id])
                if mocap_id < 0:
                    raise ValueError(f'Body {body_name!r} must have mocap="true"')
                anchor_mocap_ids.append(mocap_id)
        self._anchor_mocap_ids = torch.tensor(
            anchor_mocap_ids or [0, 0],
            dtype=torch.long,
            device=self.device,
        )
        joint_rows = [
            joint_targets_from_patterns(self.robot.joint_names, pose.joint_pos)
            for pose in self.pose_bank
        ]
        root_rows = [(*pose.root_pos, *pose.root_rot) for pose in self.pose_bank]
        latched_rows = [pose.latched for pose in self.pose_bank]
        self._pose_joints = torch.tensor(
            joint_rows, dtype=torch.float32, device=self.device
        )
        self._pose_root = torch.tensor(
            root_rows, dtype=torch.float32, device=self.device
        )
        self._pose_latched = torch.tensor(
            latched_rows, dtype=torch.bool, device=self.device
        )
        self.pose_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.swing_index = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.point_weights = torch.ones(
            self.num_envs, self.num_points, dtype=torch.float32, device=self.device
        )
        self.targets_w = torch.zeros(
            self.num_envs, self.num_points, 3, dtype=torch.float32, device=self.device
        )
        self._pending_targets = torch.ones(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._point_valid = torch.zeros(
            self.num_envs, self.num_points, dtype=torch.bool, device=self.device
        )
        self._point_dist_prev = torch.zeros(
            self.num_envs, self.num_points, dtype=torch.float32, device=self.device
        )
        self._point_weights_prev = torch.zeros(
            self.num_envs, self.num_points, dtype=torch.float32, device=self.device
        )
        self._reward_cache_step = -1
        self._reward_cache: dict[str, torch.Tensor] | None = None
        self.grip_request = torch.zeros(
            self.num_envs, 2, dtype=torch.float32, device=self.device
        )
        self.pose_latched = torch.zeros(
            self.num_envs, 2, dtype=torch.bool, device=self.device
        )
        self.attached = torch.zeros(
            self.num_envs, 2, dtype=torch.bool, device=self.device
        )
        self.grip_progress = torch.zeros(
            self.num_envs, 2, dtype=torch.float32, device=self.device
        )
        # 0 none, 1 commanded open, 2 weld-force release.
        self.release_cause = torch.zeros(
            self.num_envs, 2, dtype=torch.float32, device=self.device
        )
        self._pending_latch = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._target_caption = None
        self._gui_env = None
        self._gui_on_change = None
        self._gui_lock = threading.RLock()
        self._weight_gui_sliders: list = []
        self._gizmos_enabled_checkbox = None
        self._syncing_weight_gui = False
        self._slider_last_env_idx: int | None = None
        self._slider_last_weights: list[float | None] = []
        self._target_gizmo_handles: list = []
        self._syncing_target_gizmos = False
        self._gizmo_last_env_idx: int | None = None
        self._gizmo_last_offset: np.ndarray | None = None
        self._gizmo_last_world_pos: list[np.ndarray | None] = []
        self._viser_scene_offset = np.zeros(3, dtype=np.float64)
        self._latch_gui_bars: list = []
        self._latch_gui_captions: list = []
        self._latch_bar_handles: dict[tuple[int, int], tuple] = {}
        self._current_marker_handle = None
        self._current_marker_count = 0
        self._target_marker_handle = None
        self._target_marker_count = 0
        self._target_marker_vertices: np.ndarray | None = None
        self._target_marker_faces: np.ndarray | None = None
        self.metrics["distance"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["active_point"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["swing_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["stance_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["ground_contact"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["capture"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["release_cause"] = torch.zeros(self.num_envs, device=self.device)
        install_episode_sum_reward_logs(env)

    @property
    def num_points(self) -> int:
        return int(self._site_ids.numel())

    @property
    def point_pos_w(self) -> torch.Tensor:
        """World positions of the five sites, shape ``(num_envs, 5, 3)``."""

        return self._env.sim.data.site_xpos[:, self._site_ids]

    @property
    def command(self) -> torch.Tensor:
        """Weights, torso-frame targets, and unscaled torso-frame errors."""

        points_t = self._points_to_torso(self.point_pos_w)
        targets_t = self._points_to_torso(self.targets_w)
        return pack_body_target_command(self.point_weights, points_t, targets_t)

    @property
    def rung_endpoints_torso(self) -> torch.Tensor:
        """Both ends of every rung capsule in the torso frame.

        Shape ``(num_envs, num_rungs, 6)``. There is no latch or phase bit.
        """

        data = self._env.sim.data
        centers = data.site_xpos[:, self._rung_site_ids]
        axes = _as_rotation_matrix(data.site_xmat[:, self._rung_site_ids])[..., :, 2]
        half = self._rung_half_lengths.view(1, -1, 1)
        endpoints = torch.stack(
            (
                self._points_to_torso(centers - axes * half),
                self._points_to_torso(centers + axes * half),
            ),
            dim=-2,
        )
        return endpoints.reshape(*centers.shape[:2], 6)

    def point_distances(self) -> torch.Tensor:
        """Per-point Euclidean error, shape ``(num_envs, num_points)``."""

        return torch.linalg.vector_norm(self.point_pos_w - self.targets_w, dim=-1)

    def privileged(self) -> torch.Tensor:
        """Five raw distances and the weighted sum."""

        return pack_privileged(self.point_distances(), self.point_weights)

    def apply_grip_requests(self, request: torch.Tensor) -> None:
        """Store the grip actions. A latched hand opens after one second of -1."""

        self.grip_request = request.to(device=self.device, dtype=torch.float32).clamp(
            -1.0, 1.0
        )
        if not self.latches_enabled:
            self._force_welds_off()
            return
        step = float(self._env.step_dt) / GRIP_TRAVEL_S
        for hand_id in (0, 1):
            held = self.pose_latched[:, hand_id] & self.attached[:, hand_id]
            progress = (
                self.grip_progress[:, hand_id] + self.grip_request[:, hand_id] * step
            )
            progress = progress.clamp(0.0, 1.0)
            progress = torch.where(held, progress, self.grip_progress[:, hand_id])
            progress = torch.where(
                progress <= 1.0e-4, torch.zeros_like(progress), progress
            )
            self.grip_progress[:, hand_id] = progress
            opened = torch.where(held & (progress <= 1.0e-4))[0]
            self.release_cause[opened, hand_id] = 1.0
            self._release(opened, hand_id)

    def refresh_after_reset(self) -> None:
        """Sample targets and weld the hands the new pose marked as latched."""

        self._update_command()

    def compute(self, dt: float) -> None:
        """Sample pending targets before metrics, so a reset is visible this step."""

        self.time_left -= dt
        resample_env_ids = (self.time_left <= 0.0).nonzero().flatten()
        if len(resample_env_ids) > 0:
            self._resample(resample_env_ids)
        self._update_command()
        self._update_metrics()

    def reward_terms(self) -> dict[str, torch.Tensor]:
        """Weighted position rate and per-point distance-gain rate.

        Both terms share one sample. Gain is 0 on the first call after a
        reset and when the previous weight was 0. Changing the weights of a
        stationary body also pays 0. Ground contact zeros both rates.
        """

        step_id = int(getattr(self._env, "common_step_counter", -1))
        if self._reward_cache is not None and self._reward_cache_step == step_id:
            return self._reward_cache
        distances = self.point_distances()
        on_ground = self._on_ground()
        valid = point_gain_valid(self._point_valid, self._point_weights_prev)
        position = target_position_rate(
            weighted_distance_sum(distances, self.point_weights), on_ground
        )
        gain = target_gain_rate(
            self._point_dist_prev,
            distances,
            weights=self.point_weights,
            valid=valid,
            on_ground=on_ground,
            dt=float(self._env.step_dt),
        )
        self._point_dist_prev.copy_(distances)
        self._point_weights_prev.copy_(self.point_weights)
        self._point_valid[:] = True
        if self.latches_enabled:
            self._release_over_force_welds()
        latch = latch_break_rate(self.pose_latched, self.attached)
        self._reward_cache = {
            "target_pos": position,
            "target_gain": gain,
            "latch_break": latch,
        }
        self._reward_cache_step = step_id
        return self._reward_cache

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self._pending_targets[env_ids] = True
        self._point_valid[env_ids] = False
        self._point_dist_prev[env_ids] = 0.0
        self._point_weights_prev[env_ids] = 0.0
        self._reward_cache_step = -1
        self.grip_request[env_ids] = 0.0
        self.grip_progress[env_ids] = 0.0
        self.release_cause[env_ids] = 0.0
        self.attached[env_ids] = False
        self._write_pose(env_ids)
        self._force_welds_off(env_ids)

    def _update_command(self) -> None:
        if not self.latches_enabled:
            self._force_welds_off()
        pending = torch.where(self._pending_targets)[0]
        if pending.numel() > 0:
            self._assign_sampled_targets(pending)
            self._pending_targets[pending] = False
        self._engage_pending_latches()
        self._update_target_caption()

    def _assign_sampled_targets(self, env_ids: torch.Tensor) -> None:
        """Write a new weight vector and one limb offset. The pose stays put."""

        count = int(env_ids.numel())
        if count == 0:
            return
        points = self.point_pos_w[env_ids]
        weights, swing = sample_point_weights(count, device=self.device)
        offsets = sample_ball_offsets(
            count, float(self.cfg.target_ball_radius), device=self.device
        )
        targets = assign_targets(points, swing, offsets)
        if self._ascent is not None:
            self._ascent.apply(env_ids, points, targets, weights, swing, sample_ball_offsets)
        self.targets_w[env_ids] = targets
        self.point_weights[env_ids] = weights
        self.swing_index[env_ids] = swing
        self._point_valid[env_ids] = False
        self._reward_cache_step = -1

    def _update_metrics(self) -> None:
        distances = self.point_distances()
        self.metrics["distance"].copy_(
            weighted_distance_sum(distances, self.point_weights)
        )
        self.metrics["active_point"].copy_(self.swing_index.float())
        env_ids = torch.arange(self.num_envs, device=self.device)
        self.metrics["swing_error"].copy_(distances[env_ids, self.swing_index])
        limb = distances[:, :4]
        stance_mask = torch.ones_like(limb, dtype=torch.bool)
        limb_swing = self.swing_index < 4
        stance_mask[env_ids[limb_swing], self.swing_index[limb_swing]] = False
        stance_count = stance_mask.sum(dim=-1).clamp(min=1)
        stance = torch.where(stance_mask, limb, torch.zeros_like(limb)).sum(dim=-1)
        self.metrics["stance_error"].copy_(stance / stance_count)
        self.metrics["ground_contact"].copy_(self._on_ground().to(dtype=torch.float32))
        self.metrics["capture"].copy_(self.attached.to(dtype=torch.float32).sum(dim=-1))
        self.metrics["release_cause"].copy_(self.release_cause.max(dim=-1).values)

    def _write_pose(self, env_ids: torch.Tensor) -> None:
        count = int(env_ids.numel())
        choice = torch.randint(0, len(self.pose_bank), (count,), device=self.device)
        if self._ascent is not None:
            choice = self._ascent.reset(env_ids, choice)
        self.pose_index[env_ids] = choice
        if self.latches_enabled:
            self.pose_latched[env_ids] = self._pose_latched[choice]
            self._pending_latch[env_ids] = True
        else:
            self.pose_latched[env_ids] = False
            self._pending_latch[env_ids] = False
        self.robot.write_root_link_pose_to_sim(self._pose_root[choice], env_ids)
        self.robot.write_root_link_velocity_to_sim(
            torch.zeros(count, 6, device=self.device), env_ids
        )
        self.robot.write_joint_state_to_sim(
            self._pose_joints[choice],
            torch.zeros(count, self._pose_joints.shape[1], device=self.device),
            env_ids=env_ids,
        )

    def _force_welds_off(self, env_ids: torch.Tensor | None = None) -> None:
        data = self._env.sim.data
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None
            else env_ids
        )
        for weld_id in self._weld_ids.tolist():
            data.eq_active[ids, int(weld_id)] = False

    def _engage_pending_latches(self) -> None:
        """Weld each hand the new pose marked, at the grip site after forward."""

        if not self.latches_enabled:
            return
        pending = torch.where(self._pending_latch)[0]
        if pending.numel() == 0:
            return
        data = self._env.sim.data
        for hand_id in (0, 1):
            close = pending[self.pose_latched[pending, hand_id]]
            if close.numel() == 0:
                continue
            site_id = int(self._hand_site_ids[hand_id].item())
            mocap_id = int(self._anchor_mocap_ids[hand_id].item())
            weld_id = int(self._weld_ids[hand_id].item())
            hand_pos = data.site_xpos[close, site_id]
            hand_mat = _as_rotation_matrix(data.site_xmat[close, site_id])
            data.mocap_pos[close, mocap_id] = hand_pos
            data.mocap_quat[close, mocap_id] = _matrix_to_quaternion(hand_mat)
            data.eq_active[close, weld_id] = True
        self.attached[pending] = self.pose_latched[pending]
        self.grip_progress[pending] = self.pose_latched[pending].to(dtype=torch.float32)
        self.release_cause[pending] = 0.0
        self._pending_latch[pending] = False

    def _release(self, env_ids: torch.Tensor, hand_id: int) -> None:
        if env_ids.numel() == 0:
            return
        weld_id = int(self._weld_ids[hand_id].item())
        self._env.sim.data.eq_active[env_ids, weld_id] = False
        self.attached[env_ids, hand_id] = False
        self.grip_progress[env_ids, hand_id] = 0.0

    def _release_over_force_welds(self) -> None:
        """Open a pose latch whose weld force exceeds 100 N."""

        if not bool(self.attached.any()):
            return
        data = self._env.sim.data
        efc = data.efc
        force = weld_translational_force(
            _torch_view(efc.force),
            _torch_view(efc.type),
            _torch_view(efc.id),
            _torch_view(data.ne),
            self._weld_ids,
        )
        for hand_id in (0, 1):
            env_ids = torch.where(
                self.attached[:, hand_id] & (force[:, hand_id] > WELD_FORCE_LIMIT_N)
            )[0]
            self.release_cause[env_ids, hand_id] = 2.0
            self._release(env_ids, hand_id)

    def _on_ground(self) -> torch.Tensor:
        sensor = self._env.scene[self.cfg.ground_contact_sensor_name]
        found = sensor.data.found
        if found is None:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return found.reshape(self.num_envs, -1).any(dim=1)

    def _points_to_torso(self, points_w: torch.Tensor) -> torch.Tensor:
        torso = self._env.sim.data.xpos[:, self._torso_body_id]
        rotation = _as_rotation_matrix(
            self._env.sim.data.xmat[:, self._torso_body_id]
        )
        while torso.ndim < points_w.ndim:
            torso = torso.unsqueeze(1)
            rotation = rotation.unsqueeze(1)
        world_to_torso = rotation.transpose(-1, -2)
        return torch.matmul(world_to_torso, (points_w - torso).unsqueeze(-1)).squeeze(-1)

    def _required_id(self, object_type: mujoco.mjtObj, name: str) -> int:
        qualified = name if "/" in name else f"{self.cfg.entity_name}/{name}"
        object_id = int(
            mujoco.mj_name2id(self._env.sim.mj_model, object_type, qualified)
        )
        if object_id < 0:
            raise ValueError(
                f"MJCF object {qualified!r} ({object_type.name}) was not found"
            )
        return object_id

    def _debug_vis_impl(self, visualizer) -> None:
        self._update_target_caption()
        if hasattr(visualizer, "server"):
            self._install_viser_target_markers(visualizer)
            return
        env_indices = list(visualizer.get_env_indices(self.num_envs))
        current = self.point_pos_w.detach().cpu().numpy()
        targets = self.targets_w.detach().cpu().numpy()
        weights = self.point_weights.detach().cpu().numpy()
        for batch in env_indices:
            for point_id in range(self.num_points):
                visualizer.add_sphere(
                    current[batch, point_id],
                    0.03,
                    (0.15, 0.55, 1.0, 0.95),
                )
                visualizer.add_sphere(
                    targets[batch, point_id],
                    0.045,
                    (1.0, 0.55, 0.1, float(weights[batch, point_id])),
                )

    def _install_viser_target_markers(self, visualizer) -> None:
        if getattr(visualizer, "_target_marker_hook_installed", False):
            return
        original = visualizer._update_visualization_locked

        def _update_visualization_locked(*args, **kwargs):
            original(*args, **kwargs)
            body_xpos = args[0] if args else kwargs["body_xpos"]
            scene_offset = args[5] if len(args) > 5 else kwargs["scene_offset"]
            self._paint_viser_targets(visualizer, body_xpos, scene_offset)

        visualizer._update_visualization_locked = _update_visualization_locked
        visualizer._target_marker_hook_installed = True

    def _paint_viser_targets(self, visualizer, body_xpos: np.ndarray, scene_offset) -> None:
        enabled = (
            self.cfg.debug_vis
            and self._debug_vis_enabled
            and getattr(visualizer, "debug_visualization_enabled", True)
        )
        if not enabled:
            self._set_marker_visible(self._current_marker_handle, False)
            self._set_marker_visible(self._target_marker_handle, False)
            self._set_target_gizmos_visible(False)
            self._set_latch_bars_visible(False)
            return
        env_indices = list(visualizer.get_env_indices(body_xpos.shape[0]))
        if not env_indices:
            self._set_marker_visible(self._current_marker_handle, False)
            self._set_marker_visible(self._target_marker_handle, False)
            self._set_target_gizmos_visible(False)
            self._set_latch_bars_visible(False)
            return
        offset = np.asarray(scene_offset, dtype=np.float64)
        current = self.point_pos_w.detach().cpu().numpy()
        targets = self.targets_w.detach().cpu().numpy()
        weights = self.point_weights.detach().cpu().numpy()
        current_positions: list[np.ndarray] = []
        target_positions: list[np.ndarray] = []
        target_opacities: list[float] = []
        for batch in env_indices:
            for point_id in range(self.num_points):
                current_positions.append(self._offset_point(current[batch, point_id], offset))
                target_positions.append(self._offset_point(targets[batch, point_id], offset))
                target_opacities.append(float(weights[batch, point_id]))
        self._current_marker_handle = self._sync_viser_spheres(
            visualizer,
            "/debug/body_points",
            self._current_marker_handle,
            self._current_marker_count,
            current_positions,
            color=(38, 140, 255),
            radius=0.03,
            opacity=0.95,
        )
        self._current_marker_count = len(current_positions)
        self._target_marker_handle = self._sync_viser_spheres(
            visualizer,
            "/debug/body_targets",
            self._target_marker_handle,
            self._target_marker_count,
            target_positions,
            color=(255, 140, 26),
            radius=0.045,
            opacity=1.0,
            opacities=np.asarray(target_opacities, dtype=np.float32),
        )
        self._target_marker_count = len(target_positions)
        self._sync_viser_target_gizmos(visualizer, targets, offset, env_indices)
        self._paint_latch_bars(visualizer, offset, env_indices)

    @staticmethod
    def _offset_point(point: np.ndarray, offset: np.ndarray) -> np.ndarray:
        return (np.asarray(point, dtype=np.float64) + offset).astype(np.float32)

    @staticmethod
    def _set_marker_visible(handle, visible: bool) -> None:
        if handle is not None:
            handle.visible = visible

    def _sync_viser_spheres(
        self,
        visualizer,
        name: str,
        handle,
        previous_count: int,
        positions: list[np.ndarray],
        *,
        color: tuple[int, int, int],
        radius: float,
        opacity: float,
        opacities: np.ndarray | None = None,
    ):
        count = len(positions)
        pos = np.stack(positions).astype(np.float32)
        cols = np.tile(np.asarray(color, dtype=np.uint8), (count, 1))
        quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (count, 1))
        scales = np.full((count, 3), radius, dtype=np.float32)
        alphas = (
            np.full(count, opacity, dtype=np.float32)
            if opacities is None
            else np.asarray(opacities, dtype=np.float32)
        )
        if handle is None or previous_count != count:
            if handle is not None:
                handle.remove()
            vertices, faces = self._target_marker_mesh()
            handle = visualizer.server.scene.add_batched_meshes_simple(
                name,
                vertices,
                faces,
                batched_wxyzs=quats,
                batched_positions=pos,
                batched_scales=scales,
                batched_colors=cols,
                batched_opacities=alphas,
                opacity=1.0,
                side="double",
                cast_shadow=False,
                receive_shadow=False,
                lod="off",
            )
            return handle
        handle.batched_positions = pos
        handle.batched_wxyzs = quats
        handle.batched_scales = scales
        handle.batched_colors = cols
        handle.batched_opacities = alphas
        handle.visible = True
        return handle

    def _target_marker_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        if self._target_marker_vertices is None or self._target_marker_faces is None:
            import trimesh

            sphere = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
            self._target_marker_vertices = np.asarray(sphere.vertices, dtype=np.float32)
            self._target_marker_faces = np.asarray(sphere.faces, dtype=np.uint32)
        return self._target_marker_vertices, self._target_marker_faces

    def _paint_latch_bars(self, visualizer, offset: np.ndarray, env_indices: list[int]) -> None:
        """A horizontal bar 10 cm above each grip. Red and full means latched."""

        hands = self.point_pos_w[:, :2].detach().cpu().numpy()
        progress = self.grip_progress.detach().cpu().numpy()
        attached = self.attached.detach().cpu().numpy()
        wanted: set[tuple[int, int]] = set()
        for batch in env_indices:
            for hand_id, side in enumerate(("Left", "Right")):
                key = (int(batch), hand_id)
                wanted.add(key)
                center = self._offset_point(hands[batch, hand_id], offset)
                center[2] += LATCH_BAR_ABOVE_M
                self._sync_latch_bar(
                    visualizer,
                    key,
                    center,
                    float(progress[batch, hand_id]),
                    bool(attached[batch, hand_id]),
                    side,
                )
        for key, handles in self._latch_bar_handles.items():
            if key not in wanted:
                for handle in handles:
                    handle.visible = False

    def _sync_latch_bar(
        self,
        visualizer,
        key: tuple[int, int],
        center: np.ndarray,
        progress: float,
        latched: bool,
        side: str,
    ) -> None:
        track, fill, label = self._latch_bar_handles.get(key, (None, None, None))
        batch, hand_id = key
        if track is None:
            track = visualizer.server.scene.add_box(
                f"/debug/latch_track/{batch}_{hand_id}",
                color=(55, 55, 55),
                dimensions=(0.012, LATCH_BAR_LENGTH_M, 0.012),
                opacity=0.45,
                cast_shadow=False,
                receive_shadow=False,
                side="double",
            )
            fill = visualizer.server.scene.add_box(
                f"/debug/latch_fill/{batch}_{hand_id}",
                color=(220, 50, 50),
                dimensions=(0.014, LATCH_BAR_LENGTH_M, 0.014),
                cast_shadow=False,
                receive_shadow=False,
                side="double",
            )
            label = visualizer.server.scene.add_label(
                f"/debug/latch_label/{batch}_{hand_id}",
                grip_latch_caption(side, latched, progress),
                position=(0.0, 0.0, 0.0),
                font_size_mode="screen",
                font_screen_scale=0.7,
                anchor="bottom-center",
                depth_test=False,
            )
            self._latch_bar_handles[key] = (track, fill, label)
        fill_length, fill_offset = latch_bar_span(progress)
        track_pos = np.asarray(center, dtype=np.float32)
        fill_pos = track_pos.copy()
        fill_pos[1] += np.float32(fill_offset)
        fill_pos[2] += np.float32(0.004)
        label_pos = track_pos.copy()
        label_pos[2] += np.float32(0.035)
        track.position = tuple(float(channel) for channel in track_pos)
        track.visible = True
        fill.position = tuple(float(channel) for channel in fill_pos)
        fill.dimensions = (0.014, max(fill_length, 1.0e-4), 0.014)
        fill.color = (220, 50, 50) if latched else (40, 90, 220)
        fill.visible = fill_length > 1.0e-3
        label.position = tuple(float(channel) for channel in label_pos)
        label.text = grip_latch_caption(side, latched, progress)
        label.visible = True

    def _set_latch_bars_visible(self, visible: bool) -> None:
        for handles in self._latch_bar_handles.values():
            for handle in handles:
                handle.visible = visible

    def _set_target_gizmos_visible(self, visible: bool) -> None:
        for handle in getattr(self, "_target_gizmo_handles", ()):
            handle.visible = visible

    def _get_gui_lock(self) -> threading.RLock:
        lock = getattr(self, "_gui_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._gui_lock = lock
        return lock

    def _current_gui_env_idx(self) -> int:
        env_idx = 0 if self._gui_env is None else int(self._gui_env())
        if hasattr(self, "targets_w"):
            num_envs = int(self.targets_w.shape[0])
        elif hasattr(self, "point_weights"):
            num_envs = int(self.point_weights.shape[0])
        else:
            num_envs = int(self.num_envs)
        return min(max(env_idx, 0), max(num_envs - 1, 0))

    def _sync_viser_target_gizmos(
        self,
        visualizer,
        targets: np.ndarray,
        offset: np.ndarray,
        env_indices: list[int],
    ) -> None:
        scene = getattr(getattr(visualizer, "server", None), "scene", None)
        if scene is None or not hasattr(scene, "add_transform_controls"):
            return
        checkbox = getattr(self, "_gizmos_enabled_checkbox", None)
        gizmos_on = True if checkbox is None else bool(checkbox.value)
        env_idx = self._current_gui_env_idx()
        if not gizmos_on or env_idx not in env_indices:
            self._set_target_gizmos_visible(False)
            return

        with self._get_gui_lock():
            self._viser_scene_offset = offset.copy()
            handles = getattr(self, "_target_gizmo_handles", None)
            if not handles:
                self._target_gizmo_handles = []
                self._gizmo_last_world_pos = []
                for point_id, point_name in enumerate(self.cfg.point_names):
                    world_pos = np.asarray(targets[env_idx, point_id], dtype=np.float64)
                    display_pos = self._offset_point(world_pos, offset)
                    gizmo = scene.add_transform_controls(
                        f"/debug/body_target_gizmos/{point_name}",
                        scale=0.12,
                        disable_axes=False,
                        disable_sliders=False,
                        disable_rotations=True,
                        depth_test=False,
                        position=tuple(float(channel) for channel in display_pos),
                        visible=True,
                    )
                    gizmo.on_update(self._make_target_gizmo_callback(point_id, gizmo))
                    self._target_gizmo_handles.append(gizmo)
                    self._gizmo_last_world_pos.append(world_pos.copy())
                self._gizmo_last_env_idx = env_idx
                self._gizmo_last_offset = offset.copy()
                return

            env_changed = self._gizmo_last_env_idx != env_idx
            offset_changed = (
                self._gizmo_last_offset is None
                or not np.allclose(self._gizmo_last_offset, offset, atol=1.0e-6)
            )
            for point_id, gizmo in enumerate(handles):
                gizmo.visible = True
                world_pos = np.asarray(targets[env_idx, point_id], dtype=np.float64)
                last_world = (
                    self._gizmo_last_world_pos[point_id]
                    if point_id < len(self._gizmo_last_world_pos)
                    else None
                )
                target_changed = (
                    last_world is None
                    or not np.allclose(world_pos, last_world, atol=1.0e-5)
                )
                if env_changed or offset_changed or target_changed:
                    display_pos = self._offset_point(world_pos, offset)
                    self._syncing_target_gizmos = True
                    try:
                        gizmo.position = tuple(float(channel) for channel in display_pos)
                    finally:
                        self._syncing_target_gizmos = False
                    if point_id < len(self._gizmo_last_world_pos):
                        self._gizmo_last_world_pos[point_id] = world_pos.copy()
            self._gizmo_last_env_idx = env_idx
            self._gizmo_last_offset = offset.copy()

    def _make_target_gizmo_callback(self, point_id: int, gizmo):
        def _on_gizmo_update(event=None) -> None:
            if getattr(self, "_syncing_target_gizmos", False):
                return
            source = getattr(event, "target", None) or gizmo
            position = np.asarray(source.position, dtype=np.float64)
            if position.shape != (3,) or not np.all(np.isfinite(position)):
                return
            with self._get_gui_lock():
                env_idx = self._current_gui_env_idx()
                world_pos = position - self._viser_scene_offset
                if point_id < len(self._gizmo_last_world_pos):
                    self._gizmo_last_world_pos[point_id] = world_pos.copy()
                self._gizmo_last_env_idx = env_idx
                self.targets_w[env_idx, point_id] = torch.as_tensor(
                    world_pos,
                    device=self.targets_w.device,
                    dtype=self.targets_w.dtype,
                )
                if hasattr(self, "_point_valid"):
                    self._point_valid[env_idx, point_id] = False
                self._reward_cache_step = -1
            self._notify_gui_change()

        return _on_gizmo_update

    def _make_weight_slider_callback(self, point_id: int, slider):
        def _on_weight_update(event=None) -> None:
            if getattr(self, "_syncing_weight_gui", False):
                return
            source = getattr(event, "target", None) or slider
            value = float(np.clip(float(source.value), 0.0, 1.0))
            with self._get_gui_lock():
                env_idx = self._current_gui_env_idx()
                self.point_weights[env_idx, point_id] = value
                if point_id < len(self._slider_last_weights):
                    self._slider_last_weights[point_id] = value
                self._slider_last_env_idx = env_idx
                self._reward_cache_step = -1
            self._notify_gui_change()

        return _on_weight_update

    def _notify_gui_change(self) -> None:
        if self._target_caption is not None and hasattr(self, "metrics"):
            if (
                hasattr(self, "_env")
                and self._env is not None
                and hasattr(self, "_site_ids")
            ):
                self._update_metrics()
            self._update_target_caption()
        on_change = getattr(self, "_gui_on_change", None)
        if on_change is not None:
            on_change()

    def _sync_weight_sliders(self, env_idx: int) -> None:
        sliders = getattr(self, "_weight_gui_sliders", None)
        if not sliders:
            return
        weights = self.point_weights[env_idx].detach().tolist()
        with self._get_gui_lock():
            env_changed = self._slider_last_env_idx != env_idx
            for point_id, slider in enumerate(sliders):
                weight = float(weights[point_id])
                last = (
                    self._slider_last_weights[point_id]
                    if point_id < len(self._slider_last_weights)
                    else None
                )
                if env_changed or last is None or abs(weight - last) > 1.0e-5:
                    self._syncing_weight_gui = True
                    try:
                        slider.value = weight
                    finally:
                        self._syncing_weight_gui = False
                    if point_id < len(self._slider_last_weights):
                        self._slider_last_weights[point_id] = weight
            self._slider_last_env_idx = env_idx

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None) -> None:
        """Show the swing limb, interactive weight/target controls, and each hand's latch."""

        del name, request_action
        self._gui_env = get_env_idx
        self._gui_on_change = on_change
        self._weight_gui_sliders = []
        self._slider_last_env_idx = None
        self._slider_last_weights = []
        self._gizmos_enabled_checkbox = None
        with server.gui.add_folder("Body targets"):
            self._target_caption = server.gui.add_markdown("**Target:** —")
            if hasattr(server.gui, "add_checkbox"):
                checkbox = server.gui.add_checkbox("Drag targets", initial_value=True)
                self._gizmos_enabled_checkbox = checkbox

                @checkbox.on_update
                def _(_event=None) -> None:
                    self._set_target_gizmos_visible(bool(checkbox.value))
                    if self._gui_on_change is not None:
                        self._gui_on_change()

            if hasattr(server.gui, "add_slider") and hasattr(self, "cfg"):
                env_idx = self._current_gui_env_idx() if hasattr(self, "point_weights") else 0
                for point_id, point_name in enumerate(self.cfg.point_names):
                    initial = (
                        float(self.point_weights[env_idx, point_id].item())
                        if hasattr(self, "point_weights")
                        else 1.0
                    )
                    slider = server.gui.add_slider(
                        f"{point_name.replace('_', ' ').capitalize()} weight",
                        min=0.0,
                        max=1.0,
                        step=0.01,
                        initial_value=initial,
                    )
                    slider.on_update(self._make_weight_slider_callback(point_id, slider))
                    self._weight_gui_sliders.append(slider)
                    self._slider_last_weights.append(initial)
                self._slider_last_env_idx = env_idx
        self._latch_gui_bars = []
        self._latch_gui_captions = []
        with server.gui.add_folder("Hand latch"):
            for side in ("Left", "Right"):
                self._latch_gui_captions.append(
                    server.gui.add_markdown(grip_latch_caption(side, False, 0.0))
                )
                self._latch_gui_bars.append(server.gui.add_progress_bar(0.0))

    def _update_target_caption(self) -> None:
        handle = self._target_caption
        if handle is None:
            return
        env_idx = self._current_gui_env_idx()
        self._sync_weight_sliders(env_idx)
        point = self.cfg.point_names[int(self.swing_index[env_idx].item())]
        weights = self.point_weights[env_idx].detach().tolist()
        weight_lines = "\n\n".join(
            f"**{name.replace('_', ' ')}:** {weight:.2f}"
            for name, weight in zip(self.cfg.point_names, weights)
        )
        distance = float(self.metrics["distance"][env_idx].item())
        handle.content = (
            f"**Moving:** {point.replace('_', ' ')}\n\n"
            f"{weight_lines}\n\n"
            f"**Blue:** current points\n\n"
            f"**Orange:** targets, faded by weight\n\n"
            f"**Weighted distance:** {distance:.3f} m\n\n"
            f"{episode_reward_caption(self._episode_reward_total(env_idx))}"
        )
        self._update_latch_gui(env_idx)

    def _update_latch_gui(self, env_idx: int) -> None:
        bars = self._latch_gui_bars
        if not bars:
            return
        for hand_id, side in enumerate(("Left", "Right")):
            progress = float(self.grip_progress[env_idx, hand_id].item())
            latched = bool(self.attached[env_idx, hand_id].item())
            clamped = min(max(progress, 0.0), 1.0)
            bars[hand_id].value = clamped * 100.0
            bars[hand_id].color = (220, 50, 50) if latched else (40, 90, 220)
            self._latch_gui_captions[hand_id].content = grip_latch_caption(
                side, latched, clamped
            )

    def _episode_reward_total(self, env_idx: int) -> float:
        manager = getattr(self._env, "reward_manager", None)
        sums = getattr(manager, "_episode_sums", None)
        if not sums:
            return 0.0
        return float(sum(float(value[env_idx].item()) for value in sums.values()))


@dataclass(kw_only=True)
class BodyPointTargetCommandCfg(CommandTermCfg):
    """Configuration for :class:`BodyPointTargetCommand`."""

    entity_name: str = "robot"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    site_names: tuple[str, ...] = SITE_NAMES
    point_names: tuple[str, ...] = POINT_NAMES
    torso_body_name: str = "torso_link"
    rung_site_names: tuple[str, ...] = ()
    weld_names: tuple[str, str] = ("left_grip_weld", "right_grip_weld")
    anchor_body_names: tuple[str, str] = (
        "left_grip_anchor_body",
        "right_grip_anchor_body",
    )
    ground_contact_sensor_name: str = "ladder_ground_contact"
    pose_bank: tuple[LadderPose, ...] = ()
    ascent_pairs: str | None = None
    ascent_fraction: float = 0.5
    ascent_noise: float = 0.01
    target_ball_radius: float = TARGET_BALL_RADIUS_M
    latches_enabled: bool = True

    def build(self, env: ManagerBasedRlEnv) -> BodyPointTargetCommand:
        return BodyPointTargetCommand(self, env)


def _body_targets(env: ManagerBasedRlEnv, command_name: str) -> BodyPointTargetCommand:
    command = env.command_manager.get_term(command_name)
    if not isinstance(command, BodyPointTargetCommand):
        raise TypeError(
            f"Command {command_name!r} is {type(command).__name__}, "
            "expected BodyPointTargetCommand"
        )
    return command


def target_position_reward(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Alive bonus minus the capped weighted distance, per second."""

    return _body_targets(env, command_name).reward_terms()["target_pos"]


def latch_bar_span(progress: float, *, length: float = LATCH_BAR_LENGTH_M) -> tuple[float, float]:
    """Fill length and center offset for a bar that grows from its left end.

    The track is centered at 0 and runs along +y. Progress 0 is an empty bar.
    Progress 1 fills the track and the fill center sits on the track center.
    """

    clamped = min(max(float(progress), 0.0), 1.0)
    fill = length * clamped
    center = -0.5 * length + 0.5 * fill
    return fill, center


def latch_break_rate(
    pose_latched: torch.Tensor, attached: torch.Tensor
) -> torch.Tensor:
    """Negative rate for each hand the pose welded that is now open.

    Both arguments are boolean tensors shaped ``(num_envs, 2)``. One open
    hand costs ``LATCH_BREAK_RATE`` per second. The manager multiplies by dt.
    """

    broken = pose_latched & ~attached
    return -LATCH_BREAK_RATE * broken.to(dtype=torch.float32).sum(dim=-1)


def target_gain_reward(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Rate for twice the weighted drop in per-point distance since the previous step."""

    return _body_targets(env, command_name).reward_terms()["target_gain"]


def latch_break_reward(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Per second, minus one for each pose latch that is open."""

    return _body_targets(env, command_name).reward_terms()["latch_break"]


def body_target_rung_endpoints(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Torso-frame rung endpoints, shape ``(num_envs, num_rungs, 6)``."""

    return _body_targets(env, command_name).rung_endpoints_torso


def body_target_privileged(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Critic-only distances: five point errors and the weighted sum."""

    return _body_targets(env, command_name).privileged()
