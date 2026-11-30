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
