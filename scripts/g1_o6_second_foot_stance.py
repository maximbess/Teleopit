"""Native feedback for right-foot yaw, swing equilibrium and two opposed grasps."""

import argparse
from pathlib import Path

import mujoco as mj
from mujoco import rollout
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.g1_o6_second_foot_hover import FULL, HoverControl
from scripts.g1_o6_second_foot_matrix import NativeBranch, PARENT


class FullStance(HoverControl):
    """Use the archived hover brake for 0.5 s, then regulate all 41 actuators.

    Capture at 18.240 s; k counts 20 ms intervals after capture. A route is an
    optional world XYZ left-sole target. External tracking can adjust held and
    first just before calling command, as it does for the original hover.
    """

    def __init__(
        self, stage, data, route=None, yaw_gain=5.0, *, support_rungs=(7, 7, 0, 3)
    ):
        super().__init__(stage, data, support_rungs=support_rungs)
        self.route = route
        self.yaw_gain = yaw_gain
        self.initial_digit_forces = self.gr.loads(data, (7, 7)).ravel().copy()
        self.foot_orientation = None
        self.all_steps = 0.002 * np.vstack((np.zeros(self.m.nu), np.eye(self.m.nu)))
        self.penalty = np.diag(
            np.r_[np.full(15, 3.0), np.full(14, 8.0), np.full(12, 5.0)]
        )

    def observation(self, data):
        site = self.sites[1]
        velocity = np.zeros(6)
        mj.mj_objectVelocity(self.m, data, mj.mjtObj.mjOBJ_SITE, site, velocity, 0)
        relative = data.site_xmat[site].reshape(3, 3) @ self.foot_orientation.T
        yaw = Rotation.from_matrix(relative).as_rotvec()[2]
        return np.r_[
            self.obs(data), yaw, velocity[2], self.gr.loads(data, (7, 7)).ravel()
        ]

    def predict(self, data, baseline, refresh):
        """Forecast physical responses to one small perturbation per motor."""
        perturbations = self.all_steps if refresh else self.all_steps[:1]
        commands = baseline + perturbations
        targets = np.broadcast_to(
            commands[:, None], (len(commands), self.horizon, self.m.nu)
        ).copy()
        mj.mj_getState(self.m, data, self.state, FULL)
        states, _ = rollout.rollout(
            self.m,
            self.pool,
            self.state[None],
            targets,
            initial_warmstart=data.qacc_warmstart[None],
            persistent_pool=True,
        )
        observations = []
        for state, command in zip(states[:, -1], commands, strict=True):
            mj.mj_setState(self.m, self.scr, state, FULL)
            self.scr.ctrl[:] = command
            mj.mj_forward(self.m, self.scr)
            observations.append(self.observation(self.scr))
        return np.asarray(observations)

    def reference(self, k):
        forces = np.maximum(3.5, np.minimum(self.initial_digit_forces, 6.0))
        ref = np.r_[self.first[:24], 0.0, 0.0, forces]
        ref[3:6] = ref[9:12] = ref[15:18] = 0.0
        if self.route is not None:
            u = np.clip(k * 0.02 - 0.5, 0.0, 1.0)
            ref[6:9] += u * u * (3 - 2 * u) * (np.asarray(self.route) - self.holdpos)
        return ref

    def weights(self, predicted, ref):
        return np.r_[
            [45.0, 110.0, 50.0],
            [10.0, 30.0, 10.0],
            [48.0, 50.0, 48.0],
            [6.0, 6.0, 6.0],
            [35.0, 35.0, 35.0],
            [4.0, 4.0, 4.0],
            np.full(6, 60.0),
            self.yaw_gain,
            0.2 * self.yaw_gain,
            np.where(predicted[-10:] < ref[-10:], 0.25, 0.002),
        ]

    def command(self, data, k):
        if k < 25:
            self.gr.reserve_N = 0.6
            return super().command(data, k)
        self.gr.reserve_N = 1.8
        if self.foot_orientation is None:
            self.foot_orientation = data.site_xmat[self.sites[1]].reshape(3, 3).copy()
            self.J = None
        nominal = self.held.copy()
        carry = self.old - self.previous_nominal
        self.previous_nominal = nominal.copy()
        nominal[15:] += 0.95 * carry[15:]
        ref = self.reference(k)
        refresh = k % 3 == 1 or self.J is None
        observations = self.predict(data, nominal + self.trim, refresh)
        predicted = observations[0]
        if refresh:
            self.J = (observations[1:] - predicted).T / 0.002
        weights = self.weights(predicted, ref)
        step = np.linalg.lstsq(
            np.vstack((weights[:, None] * self.J, self.penalty)),
            np.r_[weights * (ref - predicted), -0.15 * self.trim],
            rcond=0.001,
        )[0]
        # The lower-body offset accumulates. Upper-body contact corrections are
        # carried by nominal and receive the current bounded increment.
        self.trim[15:] = 0.0
        self.trim += min(1.0, 0.005 / max(1e-9, abs(step).max())) * step
        desired = np.clip(nominal + self.trim, *self.gr.bounds.T)
        command = self.old + np.clip(desired - self.old, -0.02, 0.02)
        self.old = self.gr.command(data, command, (7, 7))
        return self.old.copy()


class LevelSoleStance(FullStance):
    """Also rotate the inward-tilted right sole toward the native tread plane."""

    def observation(self, data):
        values = super().observation(data)
        normal_x = data.site_xmat[self.sites[1]].reshape(3, 3)[0, 2]
        return np.insert(values, 26, normal_x)

    def reference(self, k):
        u = np.clip((k - 25 + 5) / 65.0, 0.0, 1.0)
        normal_x = self.foot_orientation[0, 2] * (1 - u * u * (3 - 2 * u))
        return np.insert(super().reference(k), 26, normal_x)

    def weights(self, predicted, ref):
        return np.insert(super().weights(predicted, ref), 26, 15.0)


def check_commands(archived, *, level_sole=False):
    """Recreate each command from its measured state and check the archive exactly."""
    stream = np.load(archived)
    start = 912
    segment = stream["control"] if "control" in stream else stream["ctrl"][start:-1]
    stage = NativeBranch(dict(np.load(PARENT)), start)
    data = stage.checkpoint
    controller = (LevelSoleStance if level_sole else FullStance)(stage, data)
    for k, expected in enumerate(segment):
        actual = controller.command(data, k)
        np.testing.assert_array_equal(actual, expected, err_msg=f"Command tick {k}")
        data.ctrl[:] = actual
        mj.mj_step(stage.model, data, nstep=20)
        mj.mj_forward(stage.model, data)
    print(f"Matched {len(segment)} commands on all {stage.model.nu} actuators.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--level-sole", action="store_true")
    args = parser.parse_args()
    check_commands(args.archive, level_sole=args.level_sole)
