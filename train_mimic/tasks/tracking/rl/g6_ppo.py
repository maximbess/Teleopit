"""Physical G6 vector environment and compact models for the original ladder runner."""
from math import isfinite
from pathlib import Path

import torch
from torch import nn
from tensordict import TensorDict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from rsl_rl.models import MLPModel

from train_mimic.app import build_runner_cfg_dict
from ..config.g6 import make_g6_env_cfg
from ..config.rl import make_g6_ppo_runner_cfg
from ..mdp.g6_rewards import TERMS
from ..mdp.g6_policy import PolicyInputs, empty_inputs
from .ladder_model import LadderTemporalCNNModel
from .runner import LadderOnPolicyRunner, _keep_recent_model_checkpoints

TASK = "g6_o6"
LAYOUT = "temporal-v3"
ACTOR = make_g6_ppo_runner_cfg().actor.hidden_dims
STEPS = make_g6_ppo_runner_cfg().num_steps_per_env
MINIBATCHES = make_g6_ppo_runner_cfg().algorithm.num_mini_batches
INVALID_CAUSES = ("position", "velocity", "sensor", "reward")


def runner_config():
    cfg = build_runner_cfg_dict(make_g6_ppo_runner_cfg())
    # LadderOnPolicyRunner already checks all observations and rewards for
    # NaN and Inf, then repairs bad worlds. Dones are integer masks. Avoid
    # repeating the check with a GPU synchronization per observation group.
    cfg["check_for_nan"] = False
    cfg.update(code_version="g6-o6-mjlab-" + LAYOUT, num_steps_per_env=STEPS)
    return cfg


def observations(values):
    return TensorDict({"policy": values}, batch_size=[values.shape[0]], device=values.device)


class G6VecEnv(RslRlVecEnvWrapper):
    """Use mjlab for stepping, reset, observations, termination and all seven rewards."""

    def __init__(self, count, device, seed, random_fraction, mix=None, elapsed=0):
        if torch.device(device).type == "cuda":
            import warp as wp
            wp.init()
            wp.set_device(str(device))
            wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream(device)))
        cfg = make_g6_env_cfg(count, seed, random_fraction, mix=mix, elapsed=elapsed)
        super().__init__(ManagerBasedRlEnv(cfg, device=device))
        self.samples = self.env.command_manager.get_term("ladder").samples
        self.sampler = self.samples.sampler
        self.stats = torch.zeros(4 + len(TERMS) + len(INVALID_CAUSES), device=device)
        self.bank_history = None
        self.on_step = None
        self.term_indices = [list(cfg.rewards).index(key) for key in TERMS]

    def fault_summary(self):
        """One representative physical fault per rank, after rollout collection."""
        b = self.samples
        ids = b.fault_seen.nonzero().flatten()
        if not len(ids):
            return ""
        b.fault_seen.zero_()
        i = ids[0].item()
        data = {k: v[i].tolist() for k, v in b.fault_data.items()}
        code, source, mirror, start, end, swing = map(int, data["reset"])
        family = list(b.reset_families)[code]
        pose = (b.sampler.static_poses[source]["name"] if source >= 0
                else f"window_{start}_{end}")
        parts = [f"world={i} step={data['step'][0]} family={family} pose={pose}",
                 f"mirror={mirror} swing={swing}"]
        for key, threshold, addresses in (("qpos", 100, b.model.jnt_qposadr),
                                          ("qvel", 1e4, b.model.jnt_dofadr)):
            values = data[key]
            bad = [j for j, x in enumerate(values) if not abs(x) < threshold]
            if bad:
                j = max(bad, key=lambda k: (not isfinite(values[k]),
                                            abs(values[k])))
                joint = int(addresses.searchsorted(j, side="right")) - 1
                name = b.model.joint(joint).name or "root"
                parts.append(f"{key}[{j}]={values[j]:.4g}({name},bad={len(bad)})")
        parts.append("targets_cm=" + str([round(x, 1) for x in
                                          (v * 100 for v in data["target"])]))
        return " ".join(parts)

    def step(self, actions):
        # Automatic resets inside step can replace the task on terminal transitions.
        if self.bank_history is not None:
            self.bank_history.append(self.samples.bank_ids.clone())
        obs, reward, done, extras = super().step(actions)
        term = self.env.termination_manager
        bad_reward = ~torch.isfinite(reward)
        invalid = term.get_term("invalid_state") | bad_reward
        if self.bank_history is not None:
            self.bank_history[-1].masked_fill_(invalid, -1)
        ground = term.get_term("touched_ground")
        extras["time_outs"] = extras["time_outs"] & ~ground & ~invalid
        reward = reward.masked_fill(invalid, 0.)
        self.stats[:4] += torch.stack((reward.sum(), (done.bool() & ~invalid).sum(),
                                      (ground & ~invalid).sum(), invalid.sum()))
        rates = self.env.reward_manager._step_reward[:, self.term_indices]
        self.stats[4:4+len(TERMS)] += rates.masked_fill(invalid[:, None], 0.).sum(0) * self.env.step_dt
        # A world can trip several checks. Only the union counts as invalid.
        b = self.samples
        self.stats[-len(INVALID_CAUSES):] += torch.stack(
            (b.bad_position, b.bad_velocity, b.bad_sensor, bad_reward)).sum(1)
        if self.on_step:
            self.on_step(self.env, reward, ground, rates * self.env.step_dt)
        return obs, reward, done, extras


class Trainer(LadderOnPolicyRunner):
    def __init__(self, count, device, seed, resume=None, random_fraction=.6, *,
                 log_dir=None, horizon=None, mix=None, restore_mix=False, **overrides):
        cfg = runner_config()
        cfg.update(overrides)
        if horizon is not None:
            cfg["num_steps_per_env"] = horizon
        size = count * cfg["num_steps_per_env"]
        # Small CPU smoke runs may have fewer samples than PPO minibatches.
        cfg["algorithm"]["num_mini_batches"] = max(
            n for n in range(1, MINIBATCHES+1) if size % n == 0)
        state = None
        if resume:
            state = torch.load(resume, map_location="cpu", weights_only=True)
            if (state.get("infos") or {}).get("task") != TASK:
                raise ValueError("Resume requires a G6 PPO checkpoint saved by RSL-RL.")
            if state["infos"].get("layout") != LAYOUT:
                raise ValueError("This G6 checkpoint predates temporal inputs. Use playback or start a fresh run.")
            if restore_mix and state["infos"].get("mix"):
                mix = state["infos"]["mix"]
            seed += state["iter"]
        elapsed = state["infos"].get("curriculum_updates", 0) if state else 0
        env = G6VecEnv(count, device, seed, random_fraction, mix, elapsed)
        self.on_exploration = None
        self.exploration_state = state["infos"].get("exploration", {}) if state else {}
        self.on_curriculum = None
        super().__init__(env, cfg, str(log_dir) if log_dir else None, device)
        self.alg.optimizer.register_step_pre_hook(self._guard_gradients)
        self.history = []
        self.on_iteration = None
        if state is not None:
            self.alg.load(state, None, strict=True)
            self.current_learning_iteration = state["iter"]
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
            self.env.unwrapped.common_step_counter = state["infos"]["env_state"]["common_step_counter"]
            self._project_actor_std()

    def _guard_gradients(self, optimizer, args, kwargs):
        # RSL-RL clips gradients before step. Refuse a corrupted Adam update.
        grads = [p.grad for group in optimizer.param_groups for p in group["params"]
                 if p.grad is not None]
        if not torch.isfinite(torch.stack(torch._foreach_norm(grads))).all():
            raise FloatingPointError(f"Non-finite RSL-RL gradient on {self.device} at "
                                     f"iteration {self.current_learning_iteration+1}")

    def _log_one_based_iteration(self, **kwargs):
        sampler = self.env.sampler
        if sampler.curriculum:
            sampler.curriculum.elapsed += 1
            if self.on_curriculum:
                self.on_curriculum(self, sampler.curriculum)
        stats = self.env.stats.clone()
        self.env.stats.zero_()
        if self.is_distributed:
            torch.distributed.all_reduce(stats)
        total, episodes, falls, invalid, *values = stats.tolist()
        terms = values[:len(TERMS)]
        causes = dict(zip(INVALID_CAUSES, values[len(TERMS):], strict=True))
        size = self.env.num_envs * self.cfg["num_steps_per_env"] * self.gpu_world_size
        metrics = dict(reward=total/max(1, size-invalid), episodes=episodes, falls=falls,
                       invalid_transitions=invalid, collect_s=kwargs["collect_time"],
                       learn_s=kwargs["learn_time"], learning_rate=self.alg.learning_rate,
                       **kwargs["loss_dict"])
        metrics.update({f"reward_terms/{name}": value / max(1, size-invalid)
                        for name, value in zip(TERMS, terms)})
        metrics.update({f"invalid/{name}": value for name, value in causes.items()})
        metrics["invalid_per_million"] = invalid * 1e6 / size
        if sampler.curriculum:
            from ..mdp.g6_curriculum import FAMILIES
            metrics.update({f"draws/{k}": sampler.families[k] for k in FAMILIES})
        if self.on_exploration:
            metrics.update(self.on_exploration(self, kwargs["it"], kwargs["total_it"]))
        if self.on_iteration is None:
            self.history.append(metrics)
        if self.logger.writer is not None:
            for key, value in metrics.items():
                self.logger.writer.add_scalar("G6/"+key, value, kwargs["it"])
            if invalid:
                checks = ", ".join(f"{key}={int(n)}" for key, n in causes.items() if n)
                print(f"G6 iteration {kwargs['it']} | invalid transitions "
                      f"{int(invalid)}/{size} | {checks}", flush=True)
        if invalid:
            detail = self.env.fault_summary()
            if detail:
                print(f"G6 fault iteration={kwargs['it']} rank={self.gpu_global_rank} {detail}", flush=True)
        super()._log_one_based_iteration(**kwargs)
        if self.on_iteration and self.gpu_global_rank == 0:
            self.on_iteration(self, metrics)

    def train_step(self):
        """One update for the throughput benchmark, with no checkpoint writer."""
        self.learn(1)
        return self.history[-1]

    def save(self, path, infos=None):
        path = Path(path)
        save_to_run = path.is_dir()
        if save_to_run:
            path = path / f"model_{self.current_learning_iteration}.pt"
        tmp = path.with_suffix(".tmp")
        curriculum = self.env.sampler.curriculum
        super().save(str(tmp), {**(infos or {}), "task": TASK, "layout": LAYOUT,
                                "exploration": self.exploration_state,
                                "curriculum_updates": curriculum.elapsed if curriculum else 0,
                                "mix": curriculum.mix if curriculum else None})
        tmp.replace(path)
        if save_to_run:
            # Video captures also save between regular runner checkpoints.
            _keep_recent_model_checkpoints(path.parent)
        return path


class TemporalPolicy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.inputs = None
        self.source = None

    def actor(self, obs):
        if not obs.batch_size:
            return self.model(obs.unsqueeze(0))[0]
        return self.model(obs)

    def for_source(self, source, device):
        if self.source is not source:
            self.inputs = PolicyInputs(source.model, device)
            self.source = source
        return self.inputs


def batch_action(policy, batch, device, flat=None):
    if flat is None:
        flat = batch.observe()
    temporal = isinstance(policy, TemporalPolicy)
    if hasattr(batch, "envs"):
        for env in batch.envs:
            env.legacy_actions = not temporal
    else:
        batch.legacy_actions = not temporal
    obs = policy.for_source(batch, flat.device).batch(batch, flat) if temporal else flat
    return policy.actor(obs.to(device))[:, :29]


def single_action(policy, env, flat):
    env.legacy_actions = not isinstance(policy, TemporalPolicy)
    if env.legacy_actions:
        return policy.actor(flat)
    return policy.actor(policy.for_source(env, flat.device).native([env], flat[None]))[0]


class InferencePolicy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def actor(self, values):
        shape = values.shape[:-1]
        return self.model(observations(values.reshape(-1, 43))).reshape(*shape, 29)


# Playback only for checkpoints produced before the RSL-RL migration.
def mlp(widths):
    layers = []
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        if i:
            layers.append(nn.ELU())
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)


class G6Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp([43, 512, 256, 128, 29])
        self.critic = mlp([43, 768, 512, 256, 1])
        self.log_std = nn.Parameter(torch.full((29,), -1.5))


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("infos") or {}).get("task") == TASK:
        cfg = runner_config()
        if state["infos"].get("layout") == LAYOUT:
            options = {k: cfg["actor"][k] for k in (
                "hidden_dims", "activation", "obs_normalization", "distribution_cfg", "cnn_cfg"
            )}
            actor = LadderTemporalCNNModel(empty_inputs(1), cfg["obs_groups"], "actor", 29, **options)
            actor.load_state_dict(state["actor_state_dict"])
            return TemporalPolicy(actor).eval()
        actor = MLPModel(observations(torch.zeros(1, 43)), {"actor": ["policy"]}, "actor", 29,
                         hidden_dims=ACTOR, obs_normalization=True,
                         distribution_cfg=cfg["actor"]["distribution_cfg"])
        actor.load_state_dict(state["actor_state_dict"])
        return InferencePolicy(actor).eval()
    if state.get("task") == TASK:
        model = G6Policy()
    elif "model" in state and state.get("obs_dim") == 43 and state.get("act_dim") in (29, 31):
        from scripts.g6_train import TinyActorCritic
        model = TinyActorCritic(act_dim=state["act_dim"])
    else:
        raise ValueError(f"{path} is not a physical G6 checkpoint. Welded policies are incompatible.")
    model.load_state_dict(state["model"])
    return model.eval()
