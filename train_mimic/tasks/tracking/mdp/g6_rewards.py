"""Seven ladder rewards from 96279c4, shared by native MuJoCo and Warp."""
import mujoco
import numpy as np
import torch

from .body_targets import (
    latch_break_rate, point_gain_valid, target_gain_rate, target_position_rate,
    weighted_distance_sum,
)

TERMS = ("target_pos", "target_gain", "latch_break", "action_rate_l2",
         "joint_limit", "feet_acc", "self_collisions")
CONTACT_THRESHOLD = 1.0


def collision_slots(model):
    """Map geoms to primary body IDs, secondary-only robot (0), or scene (-1)."""
    slots = np.full(model.ngeom, -1, dtype=np.int32)
    pelvis = model.body("pelvis").id
    for i, body in enumerate(model.geom_bodyid):
        ancestor = body
        while ancestor and ancestor != pelvis:
            ancestor = model.body_parentid[ancestor]
        if ancestor == pelvis:
            name = model.body(int(body)).name
            primary = name.endswith("_link") and name not in (
                "left_wrist_yaw_link", "right_wrist_yaw_link")
            slots[i] = body if primary else 0
    return slots


def native_substeps(model, data, slots, steps):
    """Count each colliding primary link once across the full control interval."""
    hits = set()
    wrench = np.empty(6)
    for _ in range(steps):
        mujoco.mj_step(model, data)
        pairs = slots[data.contact.geom]
        for i in np.flatnonzero((pairs[:, 0] >= 0) & (pairs[:, 1] >= 0)):
            mujoco.mj_contactForce(model, data, int(i), wrench)
            if np.linalg.norm(wrench[:3]) > CONTACT_THRESHOLD:
                hits.update(slot for slot in pairs[i] if slot > 0)
    return len(hits)


class LadderRewards:
    def __init__(self, model, count, device, dt, dtype=torch.float32):
        self.dt = dt
        joints = model.actuator_trnid[:29, 0]
        self.qpos_ids = torch.as_tensor(model.jnt_qposadr[joints], device=device, dtype=torch.long)
        ankles = [j for j in joints if "ankle" in model.joint(int(j)).name]
        self.ankle_ids = torch.as_tensor(model.jnt_dofadr[ankles], device=device, dtype=torch.long)
        # Original Unitree G1 articulation uses 90% of each joint range.
        limits = torch.as_tensor(model.jnt_range[joints], device=device, dtype=dtype)
        self.center = limits.mean(1)
        self.half_range = .45 * (limits[:, 1] - limits[:, 0])
        self.previous_action = torch.zeros(count, 29, dtype=dtype, device=device)
        self.previous_distance = torch.zeros(count, 5, dtype=dtype, device=device)
        self.previous_weights = torch.zeros_like(self.previous_distance)
        self.previous_targets = torch.zeros(count, 5, 3, dtype=dtype, device=device)

    def reset(self, ids):
        self.previous_action[ids] = 0
        self.previous_weights[ids] = 0
        self.previous_distance[ids] = 0

    def compute(self, points, targets, weights, required, grasp, ground, action,
                qpos, qacc, collisions):
        distance = (points - targets).norm(dim=-1)
        same_target = (targets == self.previous_targets).all(-1)
        valid = point_gain_valid(same_target, self.previous_weights)
        rates = {
            "target_pos": target_position_rate(weighted_distance_sum(distance, weights), ground),
            "target_gain": target_gain_rate(self.previous_distance, distance, weights=weights,
                                             valid=valid, on_ground=ground, dt=self.dt),
            "latch_break": latch_break_rate(required, grasp),
            "action_rate_l2": -.002 * (action - self.previous_action).square().sum(1),
            "joint_limit": -((qpos[:, self.qpos_ids] - self.center).abs()
                             - self.half_range).clamp_min(0).sum(1),
            "feet_acc": -2.5e-6 * qacc[:, self.ankle_ids].square().sum(1),
            "self_collisions": -.1 * collisions,
        }
        self.previous_distance.copy_(distance)
        self.previous_weights.copy_(weights)
        self.previous_targets.copy_(targets)
        self.previous_action.copy_(action)
        return {key: value * self.dt for key, value in rates.items()}
