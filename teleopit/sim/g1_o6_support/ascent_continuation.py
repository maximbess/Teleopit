"""Find continuation poses with unchanged contacts and positive collision clearance."""

import mujoco
import numpy as np
from scipy.optimize import least_squares

from teleopit.sim.g1_o6.diagnostics import region

from .ascent import WholeBody
from .regrasp_measure import SUPPORTS


class Continuation:
    """Use an expanded broad phase on a scratch model; all acceptance uses the original."""

    def __init__(self, model, q0):
        self.w = WholeBody(model, q0)
        self.m = model
        self.regions = [region(model, b) for b in model.geom_bodyid]
        self.names = [model.geom(g).name for g in range(model.ngeom)]
        for g, name in enumerate(self.names):
            if "ladder" in name:
                model.geom_margin[g] = max(0.005, model.geom_margin[g])
        self.rungs = {}

    def distances(self):
        w, m = self.w, self.m
        mujoco.mj_collision(m, w.data)
        contacts = {}
        for c in w.data.contact:
            if c.dist >= 0.002:
                continue
            a, b = map(int, c.geom)
            if self.names[a] in self.rungs.get(self.regions[b], ()) or self.names[
                b
            ] in self.rungs.get(self.regions[a], ()):
                continue
            body = int(m.geom_bodyid[b])
            key = (int(m.geom_bodyid[a]), body)
            if key not in contacts or contacts[key].dist > c.dist:
                contacts[key] = c
        return contacts

    def solve(
        self, targets, start, prefer, rungs, iterations=55, weight=0.00015, com_y=None
    ):
        w, m = self.w, self.m
        self.rungs = {
            name: {f"left_ladder_rung_{r:02d}" for r in allowed}
            for name, allowed in zip(SUPPORTS, rungs, strict=True)
        }
        d = w.data
        x0 = np.r_[np.zeros(6), start[w.addr]]
        dx = np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, dx, 1.0, start, prefer)
        desire = np.r_[dx[:6], prefer[w.addr]]
        lower = np.r_[np.full(6, -1.4), m.jnt_range[w.joints, 0]]
        upper = np.r_[np.full(6, 1.4), m.jnt_range[w.joints, 1]]

        def set_pose(x):
            delta = np.zeros(m.nv)
            delta[:6] = x[:6]
            d.qpos[:] = start
            mujoco.mj_integratePos(m, d.qpos, delta, 1.0)
            d.qpos[w.addr] = x[6:]
            w.fk()

        # Stable residual dimension, one signed separation per colliding body.
        last = None

        def state(x):
            nonlocal last
            if last is not None and np.array_equal(last[0], x):
                return last[1:]
            set_pose(x)
            jac, err = w.task(targets)
            if com_y is not None:
                com_jac = np.empty((3, m.nv))
                pelvis = m.body("pelvis").id
                mujoco.mj_jacSubtreeCom(m, d, com_jac, pelvis)
                jac = np.vstack((jac, com_jac[1, w.dof]))
                err = np.r_[err, com_y - d.subtree_com[pelvis, 1]]
            ce = np.zeros(m.nbody)
            cj = np.zeros((m.nbody, len(x)))
            for (a, b), c in self.distances().items():
                k = b if b != 0 else a
                if c.dist - 0.002 >= ce[k]:
                    continue
                ce[k] = c.dist - 0.002
                nb = c.frame[:3].copy()
                ja = np.zeros((3, m.nv))
                jb = np.zeros_like(ja)
                mujoco.mj_jac(m, d, ja, None, c.pos, a)
                mujoco.mj_jac(m, d, jb, None, c.pos, b)
                cj[k] = nb @ (jb - ja)[:, w.dof]
            value = np.r_[-err, ce, weight * (x - desire)]
            grad = np.vstack([jac, cj, weight * np.eye(len(x))])
            last = (x.copy(), value, grad)
            return value, grad

        sol = least_squares(
            lambda x: state(x)[0],
            np.clip(x0, lower + 1e-10, upper - 1e-10),
            jac=lambda x: state(x)[1],
            bounds=(lower, upper),
            max_nfev=iterations,
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
        )
        residual = state(sol.x)[0]
        return (
            d.qpos.copy(),
            float(abs(residual[:24]).max()),
            float(-residual[-len(x0) - m.nbody : -len(x0)].min()),
        )
