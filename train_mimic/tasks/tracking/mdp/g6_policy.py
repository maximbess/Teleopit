"""Shared physical state and controller inputs for G6 training and playback."""
import mujoco
import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from .body_targets import joint_targets_from_patterns, pack_body_target_command, pack_privileged

HISTORY = 10


def body_mapping(model):
    from mjlab.asset_zoo.robots import G1_ACTION_SCALE
    from ..config.ladder_init import LADDER_INITIAL_JOINT_POS

    names = [model.joint(int(j)).name for j in model.actuator_trnid[:29, 0]]
    scale = np.array(joint_targets_from_patterns(names, G1_ACTION_SCALE))
    if not (scale > 0).all():
        raise ValueError("Missing G1 action scale for a G6 body actuator")
    return np.array(joint_targets_from_patterns(names, LADDER_INITIAL_JOINT_POS)), scale


def empty_inputs(count):
    shapes = dict(actor=(136,), critic=(139,), critic_privileged=(6,))
    for key in ("actor", "critic"):
        shapes[key + "_history"] = (HISTORY, *shapes[key])
        shapes[key + "_ladder"] = (8, 6)
    return TensorDict({k: torch.zeros(count, *shape) for k, shape in shapes.items()}, [count])


class PolicyInputs:
    def __init__(self, model, device, noise=False):
        self.noise = noise
        self.history = {}
        self.torso = model.body("torso_link").id
        self.pelvis = model.body("pelvis").id
        self.angular = int(model.sensor("imu_ang_vel").adr[0])
        self.linear = int(model.sensor("imu_lin_vel").adr[0])
        joints = model.actuator_trnid[:29, 0]
        self.q = torch.tensor(model.jnt_qposadr[joints], device=device, dtype=torch.long)
        self.v = torch.tensor(model.jnt_dofadr[joints], device=device, dtype=torch.long)
        self.offset = torch.tensor(body_mapping(model)[0], device=device, dtype=torch.float32)
        self.amplitude = torch.tensor([.2]*3 + [.05]*3 + [.01]*29 + [1.]*29, device=device)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        ends = []
        for i in range(1, 9):
            geom = model.geom(f"left_ladder_rung_{i:02d}")
            axis = geom.size.argmax()
            delta = data.geom_xmat[geom.id].reshape(3, 3)[:, axis] * geom.size[axis]
            center = data.geom_xpos[geom.id]
            ends.extend((center - delta, center + delta))
        self.ends = torch.tensor(np.stack(ends), device=device, dtype=torch.float32)

    def batch(self, batch, flat):
        if hasattr(batch, "envs"):
            return self.native(batch.envs, flat)
        d = batch.data
        return self.frames(flat, batch.pos, batch.vel, wp.to_torch(d.xpos),
                           wp.to_torch(d.xmat), wp.to_torch(d.sensordata),
                           batch.rewards.previous_action, batch.age == 0)

    def native(self, envs, flat):
        def read(name):
            return torch.from_numpy(np.stack([getattr(e.data, name) for e in envs])).float()
        return self.frames(flat, read("qpos"), read("qvel"), read("xpos"), read("xmat"),
                           read("sensordata"), torch.cat([e.rewards.previous_action for e in envs]).float(),
                           torch.tensor([e.steps == 0 for e in envs]))

    def frames(self, flat, pos, vel, xyz, rotation, sensors, previous, reset):
        n = len(flat)
        rot = rotation.reshape(n, -1, 3, 3)
        origin = xyz[:, self.torso, None, :]
        local = (flat[:, :30].reshape(n, 10, 3) - origin) @ rot[:, self.torso]
        points, targets = local.chunk(2, dim=1)
        weights = flat[:, 30:35]
        command = pack_body_target_command(weights, points, targets)
        ladder = ((self.ends - origin) @ rot[:, self.torso]).reshape(n, 8, 6)
        state = torch.cat((sensors[:, self.angular:self.angular+3], -rot[:, self.pelvis, 2],
                           pos[:, self.q] - self.offset, vel[:, self.v]), 1)
        actor_state = state
        if self.noise:
            actor_state = state + torch.empty_like(state).uniform_(-1, 1) * self.amplitude
        extra = (previous, flat[:, 35:])
        values = dict(
            actor=torch.cat((command, actor_state, *extra), 1),
            critic=torch.cat((command, sensors[:, self.linear:self.linear+3], state, *extra), 1),
            critic_privileged=pack_privileged((targets - points).norm(dim=2), weights),
            actor_ladder=ladder, critic_ladder=ladder,
        )
        for key in ("actor", "critic"):
            current = values[key][:, None]
            history = current.expand(-1, HISTORY, -1)
            if key in self.history:
                shifted = torch.cat((self.history[key][:, 1:], current), 1)
                history = torch.where(reset[:, None, None], history, shifted)
            self.history[key] = values[key + "_history"] = history
        return TensorDict(values, [n], device=flat.device)
