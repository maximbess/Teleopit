"""Sampling and reward math for body-point targets, without a simulator."""

from __future__ import annotations

import torch

from train_mimic.tasks.tracking.mdp.body_targets import (
    COMMAND_DIM,
    LATCH_BAR_LENGTH_M,
    LATCH_BREAK_RATE,
    PRIVILEGED_DIM,
    TARGET_ALIVE_RATE,
    TARGET_BALL_RADIUS_M,
    TARGET_DISTANCE_CAP_M,
    TARGET_GAIN_SCALE,
    assign_targets,
    pack_body_target_command,
    pack_privileged,
    point_distance_sum,
    point_gain_valid,
    sample_active_indices,
    sample_ball_offsets,
    sample_point_weights,
    latch_bar_span,
    latch_break_rate,
    target_gain_rate,
    target_position_rate,
    weighted_distance_sum,
)
from train_mimic.tasks.tracking.mdp.body_targets import BodyPointTargetCommand


def test_ball_offsets_are_volume_uniform_and_inside_the_radius() -> None:
    generator = torch.Generator().manual_seed(7)
    offsets = sample_ball_offsets(
        4096, TARGET_BALL_RADIUS_M, generator=generator
    )
    radius = torch.linalg.vector_norm(offsets, dim=-1)
    assert torch.all(radius <= TARGET_BALL_RADIUS_M + 1.0e-5)
    cubed = (radius / TARGET_BALL_RADIUS_M).pow(3).mean()
    assert cubed.item() == pytest_approx(0.5, abs=0.03)


def test_one_target_moves_and_the_others_stay() -> None:
    points = torch.tensor(
        [
            [[0.0, 0.0, 1.0], [0.2, 0.0, 1.0], [0.0, 0.3, 0.2], [-0.1, 0.0, 0.2], [0.0, 0.0, 1.6]],
            [[1.0, 0.0, 0.0], [1.2, 0.0, 0.0], [1.0, 0.3, 0.1], [0.9, 0.0, 0.1], [1.0, 0.0, 0.5]],
        ]
    )
    active = torch.tensor([4, 0])
    offsets = torch.tensor([[0.1, 0.0, 0.0], [0.0, -0.05, 0.1]])
    targets = assign_targets(points, active, offsets)

    moved = torch.linalg.vector_norm(targets - points, dim=-1) > 1.0e-8
    assert moved.sum(dim=-1).tolist() == [1, 1]
    assert moved[0].tolist() == [False, False, False, False, True]
    assert moved[1].tolist() == [True, False, False, False, False]
    torch.testing.assert_close(targets[0, 4], points[0, 4] + offsets[0])
    torch.testing.assert_close(targets[1, 0], points[1, 0] + offsets[1])
    assert point_distance_sum(points, targets).tolist() == pytest_approx(
        [0.1, torch.linalg.vector_norm(offsets[1]).item()]
    )


def test_active_index_covers_each_point() -> None:
    generator = torch.Generator().manual_seed(3)
    indices = sample_active_indices(500, 5, generator=generator)
    assert set(indices.tolist()) == {0, 1, 2, 3, 4}


def test_position_rate_stays_positive_inside_the_ball_and_is_zero_on_the_ground() -> None:
    distance = torch.tensor([0.0, TARGET_BALL_RADIUS_M, TARGET_DISTANCE_CAP_M, 4.0])
    on_ground = torch.tensor([False, False, False, False])
    rate = target_position_rate(distance, on_ground)
    assert rate[1].item() > 0.0
    torch.testing.assert_close(
        rate,
        torch.tensor(
            [
                TARGET_ALIVE_RATE,
                TARGET_ALIVE_RATE - TARGET_BALL_RADIUS_M,
                TARGET_ALIVE_RATE - TARGET_DISTANCE_CAP_M,
                TARGET_ALIVE_RATE - TARGET_DISTANCE_CAP_M,
            ]
        ),
    )
    grounded = target_position_rate(distance, torch.ones(4, dtype=torch.bool))
    assert torch.all(grounded == 0.0)


def test_gain_is_zero_on_the_first_sample_and_then_telescopes() -> None:
    distances = torch.tensor([[0.20, 0.0, 0.0, 0.0, 0.0], [0.10, 0.0, 0.0, 0.0, 0.0], [0.00, 0.0, 0.0, 0.0, 0.0]])
    weights = torch.ones(1, 5)
    previous = torch.zeros(1, 5)
    valid = torch.zeros(1, 5, dtype=torch.bool)
    on_ground = torch.tensor([False])
    dt = 0.02
    paid = []
    for distance in distances:
        current = distance.view(1, 5)
        rate = target_gain_rate(
            previous,
            current,
            weights=weights,
            valid=valid,
            on_ground=on_ground,
            dt=dt,
        )
        paid.append(float((rate * dt).item()))
        previous = current.clone()
        valid = torch.ones(1, 5, dtype=torch.bool)
    assert paid[0] == 0.0
    assert paid[1] == pytest_approx(TARGET_GAIN_SCALE * (0.20 - 0.10))
    assert paid[2] == pytest_approx(TARGET_GAIN_SCALE * (0.10 - 0.00))
    assert sum(paid) == pytest_approx(TARGET_GAIN_SCALE * 0.20)
    grounded = target_gain_rate(
        torch.tensor([[0.2, 0.0, 0.0, 0.0, 0.0]]),
        torch.zeros(1, 5),
        weights=weights,
        valid=torch.ones(1, 5, dtype=torch.bool),
        on_ground=torch.tensor([True]),
        dt=dt,
    )
    assert grounded.item() == 0.0


def test_weight_sampler_keeps_at_most_one_soft_limb_and_can_zero_the_head() -> None:
    generator = torch.Generator().manual_seed(11)
    weights, swing = sample_point_weights(4096, generator=generator)
    assert weights.shape == (4096, 5)
    assert swing.shape == (4096,)
    assert int(swing.min()) == 0 and int(swing.max()) == 3
    assert torch.all((weights >= 0.0) & (weights <= 1.0))
    soft = weights[:, :4] < 0.75
    assert torch.all(soft.sum(dim=-1) <= 1)
    softened = soft.any(dim=-1)
    assert softened.float().mean().item() == pytest_approx(0.5, abs=0.03)
    assert torch.all(soft[softened].to(dtype=torch.int64).argmax(dim=-1) == swing[softened])
    zeros = weights[:, 4] == 0.0
    assert zeros.float().mean().item() == pytest_approx(0.05, abs=0.02)
    assert int(zeros.sum()) > 0


def test_weighted_position_rate_uses_the_weight_outside_each_distance() -> None:
    distances = torch.tensor([[0.20, 0.10, 0.0, 0.0, 0.50]])
    weights = torch.tensor([[1.0, 0.5, 1.0, 0.0, 0.2]])
    weighted = weighted_distance_sum(distances, weights)
    assert weighted.item() == pytest_approx(0.20 + 0.05 + 0.10)
    rate = target_position_rate(weighted, torch.tensor([False]))
    assert rate.item() == pytest_approx(TARGET_ALIVE_RATE - weighted.item())
    grounded = target_position_rate(weighted, torch.tensor([True]))
    assert grounded.item() == 0.0


def test_weight_change_on_a_stationary_body_pays_no_gain() -> None:
    distances = torch.tensor([[0.20, 0.10, 0.05, 0.00, 0.40]])
    valid = point_gain_valid(
        torch.ones(1, 5, dtype=torch.bool),
        torch.tensor([[1.0, 1.0, 0.8, 1.0, 0.2]]),
    )
    rate = target_gain_rate(
        distances,
        distances.clone(),
        weights=torch.tensor([[0.2, 0.9, 1.0, 0.75, 0.0]]),
        valid=valid,
        on_ground=torch.tensor([False]),
        dt=0.02,
    )
    assert rate.item() == 0.0


def test_target_rewrite_pays_no_gain_and_the_next_step_telescopes() -> None:
    previous = torch.tensor([[0.20, 0.0, 0.0, 0.0, 0.0]])
    rewritten = torch.tensor([[0.40, 0.0, 0.0, 0.0, 0.0]])
    weights = torch.ones(1, 5)
    invalid = point_gain_valid(
        torch.zeros(1, 5, dtype=torch.bool),
        torch.ones(1, 5),
    )
    rewrite = target_gain_rate(
        previous,
        rewritten,
        weights=weights,
        valid=invalid,
        on_ground=torch.tensor([False]),
        dt=0.02,
    )
    assert rewrite.item() == 0.0
    arrived = torch.tensor([[0.10, 0.0, 0.0, 0.0, 0.0]])
    following = target_gain_rate(
        rewritten,
        arrived,
        weights=weights,
        valid=torch.ones(1, 5, dtype=torch.bool),
        on_ground=torch.tensor([False]),
        dt=0.02,
    )
    assert (following * 0.02).item() == pytest_approx(TARGET_GAIN_SCALE * (0.40 - 0.10))
    from_zero = point_gain_valid(torch.ones(1, 5, dtype=torch.bool), torch.zeros(1, 5))
    assert not bool(from_zero.any())


def test_command_stays_35d_and_a_zero_weight_hides_the_error() -> None:
    points = torch.zeros(2, 5, 3)
    targets = torch.zeros(2, 5, 3)
    targets[0, 0] = torch.tensor([0.20, 0.0, 0.0])
    targets[1, 4] = torch.tensor([0.0, 0.05, 0.0])
    weights = torch.tensor(
        [
            [0.1, 1.0, 1.0, 1.0, 0.15],
            [1.0, 1.0, 1.0, 1.0, 0.0],
        ]
    )
    command = pack_body_target_command(weights, points, targets)
    assert command.shape == (2, COMMAND_DIM)
    torch.testing.assert_close(command[:, :5], weights)
    torch.testing.assert_close(command[0, 5:8], targets[0, 0])
    torch.testing.assert_close(command[0, 20:23], targets[0, 0] - points[0, 0])
    torch.testing.assert_close(command[1, 17:20], points[1, 4])
    torch.testing.assert_close(command[1, 32:35], torch.zeros(3))
    distances = torch.linalg.vector_norm(points - targets, dim=-1)
    privileged = pack_privileged(distances, weights)
    assert privileged.shape == (2, PRIVILEGED_DIM)
    torch.testing.assert_close(privileged[:, :5], distances)
    torch.testing.assert_close(
        privileged[:, 5], weighted_distance_sum(distances, weights)
    )


def test_latch_bar_grows_from_the_left_end() -> None:
    empty, empty_center = latch_bar_span(0.0)
    half, half_center = latch_bar_span(0.5)
    full, full_center = latch_bar_span(1.0)
    assert empty == 0.0
    assert empty_center == pytest_approx(-0.5 * LATCH_BAR_LENGTH_M)
    assert half == pytest_approx(0.5 * LATCH_BAR_LENGTH_M)
    assert half_center == pytest_approx(-0.25 * LATCH_BAR_LENGTH_M)
    assert full == pytest_approx(LATCH_BAR_LENGTH_M)
    assert full_center == pytest_approx(0.0)


def test_latch_panel_follows_each_hand() -> None:
    class _Folder:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> bool:
            return False

    class _Gui:
        def add_folder(self, name: str) -> _Folder:
            return _Folder()

        def add_markdown(self, text: str):
            return type("Caption", (), {"content": text})()

        def add_progress_bar(self, value: float):
            return type("Bar", (), {"value": value, "color": None})()

    command = object.__new__(BodyPointTargetCommand)
    command._gui_env = lambda: 0
    command._target_caption = None
    command.grip_progress = torch.tensor([[0.4, 1.0]])
    command.attached = torch.tensor([[False, True]])
    command._latch_gui_bars = []
    command._latch_gui_captions = []
    command.create_gui("ladder", type("Server", (), {"gui": _Gui()})(), lambda: 0)
    command._update_latch_gui(0)
    assert command._latch_gui_bars[0].value == pytest_approx(40.0)
    assert command._latch_gui_bars[0].color == (40, 90, 220)
    assert command._latch_gui_captions[0].content == "Left 40% open"
    assert command._latch_gui_bars[1].value == pytest_approx(100.0)
    assert command._latch_gui_bars[1].color == (220, 50, 50)
    assert command._latch_gui_captions[1].content == "Right 100% latched"


def test_an_open_pose_latch_pays_once_per_hand() -> None:
    pose_latched = torch.tensor([[True, True], [False, True], [False, False]])
    attached = torch.tensor([[True, False], [False, True], [False, False]])
    rate = latch_break_rate(pose_latched, attached)
    torch.testing.assert_close(
        rate, torch.tensor([-LATCH_BREAK_RATE, 0.0, 0.0])
    )


def test_a_second_of_release_opens_only_the_pose_latch() -> None:
    from types import SimpleNamespace

    command = object.__new__(BodyPointTargetCommand)
    command.latches_enabled = True
    command.pose_latched = torch.tensor([[True, False]])
    command.attached = torch.tensor([[True, False]])
    command.grip_progress = torch.tensor([[1.0, 0.0]])
    command.grip_request = torch.zeros(1, 2)
    command.release_cause = torch.zeros(1, 2)
    command._weld_ids = torch.tensor([3, 4])
    data = SimpleNamespace(eq_active=torch.ones(1, 8))
    command._env = SimpleNamespace(
        device="cpu", step_dt=0.02, sim=SimpleNamespace(data=data)
    )
    for _ in range(49):
        command.apply_grip_requests(torch.tensor([[-1.0, -1.0]]))
    assert command.attached.tolist() == [[True, False]]
    command.apply_grip_requests(torch.tensor([[-1.0, -1.0]]))
    assert command.attached.tolist() == [[False, False]]
    assert command.release_cause.tolist() == [[1.0, 0.0]]
    assert data.eq_active[0, 3].item() == 0.0
    assert data.eq_active[0, 4].item() == 1.0
    assert latch_break_rate(command.pose_latched, command.attached).item() == (
        -LATCH_BREAK_RATE
    )


def test_viser_target_gizmos_update_targets_and_sync_on_reset() -> None:
    from types import SimpleNamespace
    import numpy as np
    from train_mimic.tasks.tracking.mdp.body_targets import BodyPointTargetCommandCfg

    class _Gizmo:
        def __init__(self, position, visible=True):
            self.position = tuple(position)
            self.visible = visible
            self._callbacks = []

        def on_update(self, fn):
            self._callbacks.append(fn)
            return fn

        def drag_to(self, position):
            self.position = tuple(position)
            for fn in self._callbacks:
                fn(SimpleNamespace(target=self))

    class _Scene:
        def __init__(self):
            self.gizmos = {}

        def add_transform_controls(self, name, **kwargs):
            handle = _Gizmo(kwargs["position"], kwargs.get("visible", True))
            self.gizmos[name] = handle
            return handle

    scene = _Scene()
    visualizer = SimpleNamespace(server=SimpleNamespace(scene=scene))
    selected_env = [0]
    changed = [0]

    command = object.__new__(BodyPointTargetCommand)
    command.cfg = BodyPointTargetCommandCfg()
    command._gui_env = lambda: selected_env[0]
    command._gui_on_change = lambda: changed.__setitem__(0, changed[0] + 1)
    command._target_caption = None
    command._gizmos_enabled_checkbox = None
    command._target_gizmo_handles = []
    command._gizmo_last_world_pos = []
    command._gizmo_last_env_idx = None
    command._gizmo_last_offset = None
    command._viser_scene_offset = np.zeros(3, dtype=np.float64)
    command.targets_w = torch.zeros(2, 5, 3, dtype=torch.float32)
    command.targets_w[0, 0] = torch.tensor([0.1, 0.2, 1.0])
    command.targets_w[1, 0] = torch.tensor([0.5, -0.3, 1.4])
    command._point_valid = torch.ones(2, 5, dtype=torch.bool)
    command._reward_cache_step = 42

    offset = np.array([1.0, 2.0, 0.5], dtype=np.float64)
    command._sync_viser_target_gizmos(
        visualizer, command.targets_w.numpy(), offset, [0, 1]
    )
    assert len(scene.gizmos) == 5
    left_gizmo = scene.gizmos["/debug/body_target_gizmos/left_hand"]
    assert left_gizmo.position == pytest_approx((1.1, 2.2, 1.5), abs=1e-5)

    # Dragging the gizmo in Viser updates targets_w in world coordinates.
    left_gizmo.drag_to((1.35, 2.15, 1.75))
    torch.testing.assert_close(
        command.targets_w[0, 0], torch.tensor([0.35, 0.15, 1.25])
    )
    assert not bool(command._point_valid[0, 0].item())
    assert command._reward_cache_step == -1
    assert changed[0] == 1

    # Re-painting without a target change does not overwrite the gizmo.
    command._sync_viser_target_gizmos(
        visualizer, command.targets_w.numpy(), offset, [0, 1]
    )
    assert left_gizmo.position == pytest_approx((1.35, 2.15, 1.75), abs=1e-5)

    # Resampling targets on reset moves the gizmo back to the new target.
    command.targets_w[0, 0] = torch.tensor([-0.2, 0.4, 0.9])
    command._sync_viser_target_gizmos(
        visualizer, command.targets_w.numpy(), offset, [0, 1]
    )
    assert left_gizmo.position == pytest_approx((0.8, 2.4, 1.4), abs=1e-5)
    assert changed[0] == 1

    # Switching selected env jumps the gizmo to that env's target.
    selected_env[0] = 1
    command._sync_viser_target_gizmos(
        visualizer, command.targets_w.numpy(), offset, [0, 1]
    )
    assert left_gizmo.position == pytest_approx((1.5, 1.7, 1.9), abs=1e-5)


def test_viser_weight_sliders_update_weights_and_sync_on_reset() -> None:
    from types import SimpleNamespace
    from train_mimic.tasks.tracking.mdp.body_targets import BodyPointTargetCommandCfg

    class _Folder:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> bool:
            return False

    class _Control:
        def __init__(self, value):
            self.value = value
            self._callbacks = []

        def on_update(self, fn):
            self._callbacks.append(fn)
            return fn

        def set_from_user(self, value):
            self.value = value
            for fn in self._callbacks:
                fn(SimpleNamespace(target=self))

    class _Gui:
        def __init__(self):
            self.sliders = {}
            self.checkboxes = {}

        def add_folder(self, name: str) -> _Folder:
            return _Folder()

        def add_markdown(self, text: str):
            return SimpleNamespace(content=text)

        def add_progress_bar(self, value: float):
            return SimpleNamespace(value=value, color=None)

        def add_checkbox(self, label: str, initial_value: bool = True):
            ctrl = _Control(initial_value)
            self.checkboxes[label] = ctrl
            return ctrl

        def add_slider(self, label: str, **kwargs):
            ctrl = _Control(kwargs["initial_value"])
            self.sliders[label] = ctrl
            return ctrl

    gui = _Gui()
    selected_env = [0]
    changed = [0]

    command = object.__new__(BodyPointTargetCommand)
    command.cfg = BodyPointTargetCommandCfg()
    command.point_weights = torch.tensor(
        [
            [0.9, 0.8, 0.7, 0.6, 0.2],
            [0.4, 0.5, 1.0, 0.9, 0.0],
        ],
        dtype=torch.float32,
    )
    command.swing_index = torch.tensor([0, 2], dtype=torch.long)
    command.metrics = {"distance": torch.tensor([0.1, 0.2])}
    command.grip_progress = torch.zeros(2, 2)
    command.attached = torch.zeros(2, 2, dtype=torch.bool)
    command._env = None
    command._reward_cache_step = 7
    command._target_gizmo_handles = [SimpleNamespace(visible=True)]

    command.create_gui(
        "ladder",
        SimpleNamespace(gui=gui),
        lambda: selected_env[0],
        on_change=lambda: changed.__setitem__(0, changed[0] + 1),
    )
    assert len(gui.sliders) == 5
    assert gui.sliders["Left hand weight"].value == pytest_approx(0.9)
    assert gui.sliders["Head weight"].value == pytest_approx(0.2)

    # Moving a slider updates point_weights and invalidates reward cache.
    gui.sliders["Head weight"].set_from_user(0.0)
    assert command.point_weights[0, 4].item() == pytest_approx(0.0)
    assert command._reward_cache_step == -1
    assert changed[0] == 1

    # Resampling weights on reset syncs sliders back without triggering on_change.
    command.point_weights[0, 4] = 0.75
    command._update_target_caption()
    assert gui.sliders["Head weight"].value == pytest_approx(0.75)
    assert changed[0] == 1

    # Switching env syncs sliders to the new env.
    selected_env[0] = 1
    command._update_target_caption()
    assert gui.sliders["Left hand weight"].value == pytest_approx(0.4)
    assert gui.sliders["Head weight"].value == pytest_approx(0.0)

    # Toggling the Drag targets checkbox hides and shows gizmos.
    gui.checkboxes["Drag targets"].set_from_user(False)
    assert command._target_gizmo_handles[0].visible is False
    gui.checkboxes["Drag targets"].set_from_user(True)
    assert command._target_gizmo_handles[0].visible is True


def pytest_approx(value: float, abs: float | None = None):
    import pytest

    if abs is None:
        return pytest.approx(value)
    return pytest.approx(value, abs=abs)
