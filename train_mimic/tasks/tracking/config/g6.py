"""G6 scene and scripted O6 hands for the original mjlab five-point task."""
from copy import copy
from dataclasses import dataclass
from functools import lru_cache

import mujoco
import torch
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from teleopit.sim.g1_o6.config import Config
from teleopit.sim.g1_o6.model import build_model
from teleopit.sim.ladder_config import geometry_matrix
from .env import (make_g1_ladder_rl_env_cfg, _remove_embedded_ladder_floor,
                  _remove_embedded_ladder_lights, _LADDER_ARM_EFFORT_SCALE)
from ..mdp.body_targets import BodyPointTargetCommand, BodyPointTargetCommandCfg
from ..mdp.g6_batch import PhysicalSamples
from ..mdp.g6_controller import SITE_NAMES
from ..mdp.g6_sample import load_training_sampler

RUNGS = tuple(f"left_ladder_rung_{i:02d}_token" for i in range(1, 9))


@lru_cache(maxsize=1)
def _scene_xml():
    return build_model(Config(), ladder=geometry_matrix()["G6"])[1]


def _symmetrize_limb_collisions(spec):
    """Reuse each left convex part reflected in its paired right body frame."""
    # The source shoulder offsets differ by 10 micrometres, displacing
    # every right arm and hand collider even with identical local meshes.
    spec.body("right_shoulder_pitch_link").pos[1] = -spec.body("left_shoulder_pitch_link").pos[1]
    for left in spec.bodies:
        if not left.name.startswith("left_"):
            continue
        parts = [g for g in left.geoms if "_omni_" in g.name]
        if not parts:
            continue
        right = spec.body("right_" + left.name[5:])
        counterparts = [g for g in right.geoms if "_omni_" in g.name]
        for src, dst in zip(parts, counterparts, strict=True):
            # Omni parts are authored in body coordinates. Keep the right
            # geom names and contact parameters for the hand/foot classifiers.
            mesh = spec.mesh(dst.meshname)
            mesh.file = spec.mesh(src.meshname).file
            mesh.scale[:] = [1, -1, 1]


def _robot_spec():
    spec = mujoco.MjSpec.from_string(_scene_xml())
    _symmetrize_limb_collisions(spec)
    for actuator in spec.actuators:
        if actuator.name.endswith("_joint") and any(
            group in actuator.name for group in ("shoulder", "elbow", "wrist")
        ):
            actuator.forcerange[:] *= _LADDER_ARM_EFFORT_SCALE
    return spec


def g6_spec():
    spec = _robot_spec()
    # mjlab applies the global options after attaching the robot to the scene.
    defaults = mujoco.MjOption()
    for field in ("cone", "integrator", "iterations", "timestep", "tolerance"):
        setattr(spec.option, field, getattr(defaults, field))
    _remove_embedded_ladder_floor(spec)
    _remove_embedded_ladder_lights(spec)
    # Sites are measurement frames only. The imported rung boxes remain unchanged.
    spec.body("torso_link").add_site(name="head_site", pos=[0, 0, .43], size=[.001, 0, 0])
    for name in RUNGS:
        geom = spec.geom(name.removesuffix("_token"))
        spec.body("left_ladder_body").add_site(
            name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=geom.pos,
            quat=[2**-.5, -2**-.5, 0, 0], size=[.001, geom.size[1], 0],
            rgba=[0, 0, 0, 0])
    return spec


@dataclass(kw_only=True)
class G6CommandCfg(BodyPointTargetCommandCfg):
    random_fraction: float = .6
    mix: dict | None = None
    elapsed: int = 0

    def build(self, env):
        return G6Command(self, env)


class G6Command(BodyPointTargetCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        b = self.samples = PhysicalSamples()
        b.model, b.data = env.sim.mj_model, env.sim.wp_data
        b.device, b.count = env.device, env.num_envs
        b.sampler = load_training_sampler(seed=env.cfg.seed, random_fraction=cfg.random_fraction)
        if cfg.mix is not None:
            b.sampler.enable_curriculum(cfg.mix, cfg.elapsed)
        b.init_samples()
        self.targets_w, self.point_weights = b.targets, b.weights
        self.hand_state = torch.zeros(self.num_envs, 8, device=self.device)
        self.body_ids = torch.tensor(self.robot.find_joints(".*_joint")[0], device=self.device)
        self.metrics.pop("release_cause")

    def _resample_command(self, env_ids):
        b = self.samples
        b.draw(env_ids)
        self.robot.set_joint_position_target(
            b.ctrl[env_ids, :29], joint_ids=self.body_ids, env_ids=env_ids[:, None])
        self._point_valid[env_ids] = False
        self._reward_cache = None

    def refresh_after_reset(self):
        self.measure()

    def measure(self):
        b = self.samples
        self.hand_state = b.measure_hands()
        self.attached = b.grasp
        self.pose_latched = torch.where(b.demo[:, None], b.demo_support[b.frames],
                                        b.static_rungs[:, :2] > 0) & (b.request > 0)

    def compute(self, dt):
        self.measure()
        distances = self.point_distances()
        self.metrics["distance"].copy_((distances * self.point_weights).sum(1))
        moving = self.samples.moving
        self.metrics["active_point"].copy_(torch.where(
            moving.sum(1) == 1, moving.int().argmax(1), -1))
        for name, mask in (("swing_error", moving), ("stance_error", ~moving)):
            error = (distances[:, :4] * mask).sum(1) / mask.sum(1).clamp_min(1)
            self.metrics[name].copy_(error)
        self.metrics["capture"].copy_(self.attached.sum(1))
        self.metrics["ground_contact"].copy_(self._on_ground())

    def reward_terms(self):
        if self._reward_cache_step != self._env.common_step_counter:
            self.measure()
        return super().reward_terms()


def hand_state(env):
    return env.command_manager.get_term("ladder").hand_state


class BodyAndHands(JointPositionAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        # Once per policy action. apply_actions runs once per physics substep.
        b = self._env.command_manager.get_term("ladder").samples
        b.apply_fingers()
        b.frames.add_(1).clamp_max_(b.end_frames)


@dataclass(kw_only=True)
class BodyAndHandsCfg(JointPositionActionCfg):
    def build(self, env):
        return BodyAndHands(self, env)


def invalid_state(env):
    term = env.command_manager.get_term("ladder")
    b = term.samples
    # Keep the masks before mjlab replaces terminated worlds with fresh poses.
    # Negating '<' also catches NaNs, which would pass a simple '>=' check.
    b.bad_position = ~(b.pos.abs() < 100).all(1)
    b.bad_velocity = ~(b.vel.abs() < 1e4).all(1)
    b.bad_sensor = ~(env.sim.data.sensordata[:, :6].abs() < 1e4).all(1)
    bad = b.bad_position | b.bad_velocity | b.bad_sensor
    # Capture the last fault per world before the automatic reset. Keep all
    # data on device until the runner has its iteration-level invalid count.
    b.fault_seen.logical_or_(bad)
    for name, value in (("qpos", b.pos), ("qvel", b.vel), ("reset", b.reset_info),
                        ("step", env.episode_length_buf[:, None]),
                        ("target", b.targets.flatten(1))):
        if name not in b.fault_data:
            b.fault_data[name] = torch.zeros_like(value)
        dest = b.fault_data[name]
        torch.where(bad[:, None], value, dest, out=dest)
    return bad


def make_g6_env_cfg(count=1, seed=42, random_fraction=.6, *, play=False, mix=None, elapsed=0):
    cfg = make_g1_ladder_rl_env_cfg()
    cfg.seed = seed
    cfg.scene.num_envs = count
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = g6_spec
    robot.collisions = ()
    robot.articulation = EntityArticulationInfoCfg(
        actuators=(XmlActuatorCfg(target_names_expr=(".*_joint",)),),
        soft_joint_pos_limit_factor=.9)
    cfg.actions.pop("grip")
    cfg.actions["joint_pos"] = BodyAndHandsCfg(
        entity_name="robot", actuator_names=(".*_joint",),
        scale=cfg.actions["joint_pos"].scale, use_default_offset=True)
    cfg.commands["ladder"] = G6CommandCfg(
        entity_name="robot", site_names=SITE_NAMES, rung_site_names=RUNGS,
        ground_contact_sensor_name=cfg.commands["ladder"].ground_contact_sensor_name,
        pose_bank=cfg.commands["ladder"].pose_bank[:1], latches_enabled=False,
        random_fraction=random_fraction, mix=mix, elapsed=elapsed)
    for group in ("actor", "critic", "actor_history", "critic_history"):
        obs = cfg.observations[group]
        for name in ("joint_pos", "joint_vel"):
            obs.terms[name].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(".*_joint",))
        obs.terms["hand_state"] = ObservationTermCfg(func=hand_state)
        if play:
            obs.enable_corruption = False
    cfg.events = {} if play else {k: cfg.events[k] for k in ("physics_material", "base_com")}
    cfg.rewards["joint_limit"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(".*_joint",))
    cfg.terminations["invalid_state"] = TerminationTermCfg(func=invalid_state)
    # O6 contact classification uses the elliptic normal-force row.
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.mujoco.disableflags = ("multiccd",)
    return cfg

@lru_cache(maxsize=1)
def _native_model():
    model = _robot_spec().compile()
    make_g6_env_cfg().sim.mujoco.apply(model)
    return model


def playback_model():
    """Independent native copy of the same model used in managed training."""
    return copy(_native_model())
