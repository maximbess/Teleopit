import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1_o6_second_foot_swing import motion_target


def test_turn_precedes_the_measured_lift_and_keeps_stance_sites_fixed():
    sites = np.array(
        [
            [-0.74, 0.11, 0.62],
            [-0.65, -0.13, 0.82],
            [-0.25, 0.17, 1.9],
            [-0.25, -0.17, 1.9],
        ]
    )
    frames = np.repeat(np.eye(3)[None], 4, axis=0)
    com = np.array([-0.62, 0.025, 1.36])
    moved, rotated, target_com = motion_target(0.4, sites, frames, com)
    np.testing.assert_array_equal(moved, sites)
    np.testing.assert_array_equal(target_com, com)
    u = 0.4 / 1.8
    phase = u * u * (3 - 2 * u)
    np.testing.assert_allclose(
        rotated[0],
        Rotation.from_euler("ZY", [65 * phase, 9 * phase], degrees=True).as_matrix(),
    )
    moved, rotated, target_com = motion_target(5.8, sites, frames, com)
    np.testing.assert_allclose(moved[0], [-0.586, 0.135, 0.821])
    np.testing.assert_array_equal(moved[1:], sites[1:])
    np.testing.assert_array_equal(rotated[1:], frames[1:])
    np.testing.assert_allclose(target_com - com, [0.008, -0.035, 0.095])


def test_corridor_step_trades_forward_reach_for_thigh_clearance():
    from scripts.g1_o6_second_foot_swing import corridor_step

    jacobian = np.zeros((3, 6))
    jacobian[0, 0] = 1
    jacobian[1, 1] = 1
    jacobian[2, 0] = -1
    bounds = np.tile([-0.18, 0.18], (6, 1))
    goal = np.array([0.040, 0.020])
    for gap, expected_forward in ((0.20, 0.04 / 1.002), (0.062, 0.04 / 17.002)):
        delta = corridor_step(np.array([0.0, 0.0, gap]), jacobian, goal, bounds)
        np.testing.assert_allclose(
            delta[:2], [expected_forward, 0.02 / 1.002], atol=2e-6
        )
        np.testing.assert_array_equal(delta[2:], 0)
