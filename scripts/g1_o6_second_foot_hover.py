"""Native contact-equilibrium and limited predictive feedback for a three-support G6 hover."""

import argparse
import copy
from pathlib import Path
import mujoco as mj
from mujoco import rollout
import numpy as np
from scipy.optimize import linprog

from scripts.g1_o6_second_foot_matrix import NativeBranch, PARENT, fault
from teleopit.sim.g1_o6_support.ascent_feet import StaticSupport
from teleopit.sim.g1_o6_support.ascent_grasp_feedback import GraspFeedback
from teleopit.sim.g1_o6_support.pose_contacts import FINGERS

FULL = mj.mjtState.mjSTATE_FULLPHYSICS


def equilibrium(model, live, rungs=(7, 7, 0, 3)):
    """Return a static witness as close as possible to native capture torques and forces."""
    static = StaticSupport(model)
    static_pose = static.data
    static_pose.qpos[:] = live.qpos
    mj.mj_forward(model, static_pose)
    targets, patches = static._patches(rungs)
    contact_map = np.concatenate([patch.jacobian for patch in patches]).T
    bias = static.projection.T @ (static_pose.qfrc_bias - static_pose.qfrc_passive)
    ray_count = contact_map.shape[1]
    ray_basis = np.eye(ray_count).reshape(-1, 4, ray_count)
    # Four friction-cone rays per native contact. Match contact forces in world axes.
    contact_force_rows = []
    measured_forces = []
    digit_load_rows = []
    contact_weights = []
    for i, patch in enumerate(patches):
        index = min(
            range(live.ncon),
            key=lambda k: np.linalg.norm(live.contact[k].pos - patch.position),
        )
        contact = live.contact[index]
        wrench = np.zeros(6)
        mj.mj_contactForce(model, live, index, wrench)
        sign = 1 if int(contact.geom[0]) in targets.values() else -1
        world = sign * (wrench[:3] @ contact.frame.reshape(3, 3))
        contact_force_rows.extend(patch.rays.T @ ray_basis[i])
        measured_forces.extend(world)
        contact_weights.extend([1 / 6] * 3)
    rows = np.vstack([contact_map[6:], contact_force_rows])
    reference = np.r_[bias[6:] - live.actuator_force, measured_forces]
    cost = np.r_[
        1 / np.maximum(0.3, 0.045 * model.actuator_forcerange[:, 1]), contact_weights
    ]
    error_count = len(rows)
    error_basis = np.eye(error_count)
    A = np.vstack(
        [np.column_stack((rows, -error_basis)), np.column_stack((-rows, -error_basis))]
    )
    b = np.r_[reference, -reference]
    for limb in ("left_hand", "right_hand"):
        if limb not in targets:
            continue
        for digit in FINGERS:
            row = np.concatenate(
                [
                    np.ones(4) * (patch.limb == limb and patch.group == digit)
                    for patch in patches
                ]
            )
            digit_load_rows.append(row)
    if digit_load_rows:
        count = len(digit_load_rows)
        A = np.vstack(
            (
                A,
                np.column_stack(
                    (-np.array(digit_load_rows), np.zeros((count, error_count)))
                ),
            )
        )
        b = np.r_[b, np.full(count, -0.5)]
    # Bound both signs of every native motor torque and balance the six free-root DOFs.
    torque_limits = model.actuator_forcerange
    A = np.vstack(
        (
            A,
            np.column_stack((contact_map[6:], np.zeros((model.nu, error_count)))),
            np.column_stack((-contact_map[6:], np.zeros((model.nu, error_count)))),
        )
    )
    b = np.r_[b, bias[6:] - torque_limits[:, 0], torque_limits[:, 1] - bias[6:]]
    solution = linprog(
        np.r_[np.zeros(ray_count), cost],
        A_ub=A,
        b_ub=b,
        A_eq=np.column_stack((contact_map[:6], np.zeros((6, error_count)))),
        b_eq=bias[:6],
        bounds=(0, None),
        method="highs",
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    coefficients = solution.x[:ray_count]
    return bias[6:] - contact_map[6:] @ coefficients


class HoverControl:
    """Arrest the free swing with native stance, leg and grasp servos.

    A caller may add a leg target offset to held[:6] and set route to a world XYZ
    left-sole target. The route blend begins 0.5 s after capture and lasts 1 s.
    The k argument counts the elapsed 20 ms periods from capture.
    """

    def __init__(self, stage, data, *, support_rungs=(7, 7, 0, 3)):
        self.m = stage.model
        self.horizon = 100
        self.pel = stage.pelvis
        self.pool = [mj.MjData(self.m) for _ in range(4)]
        self.scr = mj.MjData(self.m)
        self.gr = GraspFeedback(self.m, reserve_N=0.6)
        self.state = np.empty(mj.mj_stateSize(self.m, FULL))
        self.sites = [
            self.m.site(name).id
            for name in (
                "left_foot",
                "right_foot",
                "left_o6_wrist_mount",
                "right_o6_wrist_mount",
            )
        ]
        self.held = (
            data.actuator_length.copy()
            + equilibrium(self.m, data, support_rungs) / self.m.actuator_gainprm[:, 0]
        )
        self.held[29:] = data.ctrl[29:]
        self.orig = data.ctrl.copy()
        self.first = self.obs(data).copy()
        self.old = self.orig.copy()
        self.holdpos = data.site("left_foot").xpos.copy()
        self.route = None
        # The first row is the unperturbed native lookahead.
        self.steps = 0.002 * np.vstack(
            [np.zeros((1, self.m.nu)), np.eye(self.m.nu)[:15]]
        )
        self.J = None
        self.trim = np.zeros(self.m.nu)
        self.previous_nominal = self.orig.copy()

    def obs(self, d):
        m = self.m
        mj.mj_subtreeVel(m, d)
        vs = [np.zeros(6), np.zeros(6)]
        for sid, v in zip(self.sites[:2], vs):
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_SITE, sid, v, 0)
        return np.r_[
            d.subtree_com[self.pel],
            d.subtree_linvel[self.pel],
            d.site_xpos[self.sites[0]],
            vs[0][3:],
            d.site_xpos[self.sites[1]],
            vs[1][3:],
            d.site_xpos[self.sites[2:]].ravel(),
        ]

    def update_trim(self, d, k, nominal, ref):
        # Stance and swing controls act on COM/sole velocities, hands keep the grasp servo.
        baseline = nominal + self.trim
        mj.mj_getState(self.m, d, self.state, FULL)
        refresh = k % 4 == 2 or self.J is None
        perturbations = self.steps if refresh else self.steps[:1]
        targets_by_trial = baseline + perturbations
        targets = np.broadcast_to(
            targets_by_trial[:, None], (len(perturbations), self.horizon, self.m.nu)
        ).copy()
        states, _ = rollout.rollout(
            self.m,
            self.pool,
            self.state[None],
            targets,
            initial_warmstart=d.qacc_warmstart[None],
            persistent_pool=True,
        )
        observations = []
        for predicted_state, target in zip(states[:, -1], targets_by_trial):
            mj.mj_setState(self.m, self.scr, predicted_state, FULL)
            self.scr.ctrl[:] = target
            mj.mj_forward(self.m, self.scr)
            observations.append(self.obs(self.scr))
        observations = np.array(observations)
        nominal_observation = observations[0]
        if refresh:
            self.J = (observations[1:] - nominal_observation).T / 0.002
        weights = np.r_[
            np.repeat(20.0, 3),
            np.repeat(4.0, 3),
            np.repeat(32.0, 3),
            np.repeat(4.0, 3),
            np.repeat(25.0, 3),
            np.repeat(3.0, 3),
            np.repeat(50.0, 6),
        ]
        step = np.linalg.lstsq(
            np.vstack((weights[:, None] * self.J, 3 * np.eye(15))),
            np.r_[weights * (ref - nominal_observation), -0.7 * self.trim[:15]],
            rcond=0.001,
        )[0]
        scale = min(1.0, 0.0025 / (1e-9 + abs(step).max()))
        self.trim[:15] += scale * step

    def command(self, d, k):
        t = k * 0.02
        u = np.clip((t + 0.02) / 0.18, 0, 1)
        nominal = self.orig + u * u * (3 - 2 * u) * (self.held - self.orig)
        # Carry the previously accepted hand trim between ticks exactly as the hold.
        carry = self.old - self.previous_nominal
        self.previous_nominal = nominal.copy()
        nominal[15:] += 0.95 * carry[15:]
        if t >= 0.20:
            ref = self.first.copy()
            ref[3:6] = ref[9:12] = ref[15:18] = 0
            if self.route is not None and t >= 0.50:
                alpha = np.clip((t - 0.50) / 1.0, 0, 1)
                ref[6:9] += (alpha**2 * (3 - 2 * alpha)) * (
                    np.array(self.route) - self.holdpos
                )
            self.update_trim(d, k, nominal, ref)
        cmd = self.old + np.clip(nominal + self.trim - self.old, -0.02, 0.02)
        self.old = self.gr.command(d, cmd, (7, 7))
        return self.old.copy()


def generate(output):
    with np.load(PARENT) as source:
        stage = NativeBranch(dict(source), 912)
    model, data = stage.model, copy.copy(stage.checkpoint)
    control = HoverControl(stage, data)
    commands = []
    for k in range(125):
        data.ctrl[:] = control.command(data, k)
        commands.append(data.ctrl.copy())
        for sub in range(20):
            mj.mj_step(model, data)
            reason = fault(
                stage.reader.read(data), "left_foot_traverse", stage.gap.minimum(data)
            )
            if reason:
                print(f"{18.24 + k * 0.02 + sub * 0.001:.3f} s: {reason}")
                np.savez_compressed(
                    output,
                    time=18.24 + np.arange(len(commands)) * 0.02,
                    control=commands,
                )
                return
        mj.mj_forward(model, data)
    np.savez_compressed(
        output, time=18.24 + np.arange(len(commands)) * 0.02, control=commands
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    generate(args.out)
