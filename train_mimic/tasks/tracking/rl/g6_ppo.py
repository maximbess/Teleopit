"""Compact actor/critic and synchronous on-policy G6 training."""
from pathlib import Path
import time

import torch
from torch import nn
from torch.distributed import is_initialized, all_reduce, get_world_size

from ..mdp.g6_batch import Batch, NativeBatch

TASK = "g6_o6"
STEPS = 24
MINIBATCHES = 4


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

    def forward(self, obs):
        mean = self.actor(obs)
        dist = torch.distributions.Normal(mean, self.log_std.clamp(-4, 0).exp(), validate_args=False)
        return dist, self.critic(obs).squeeze(-1)


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("task") == TASK:
        model = G6Policy()
    elif "model" in state and state.get("obs_dim") == 43 and state.get("act_dim") in (29, 31):
        from scripts.g6_train import TinyActorCritic
        model = TinyActorCritic(act_dim=state["act_dim"])
    else:
        raise ValueError(f"{path} is not a physical G6 checkpoint. Welded policies are incompatible.")
    model.load_state_dict(state["model"])
    return model.eval()


class Trainer:
    def __init__(self, count, device, seed, resume=None, random_fraction=.6):
        self.device = torch.device(device)
        self.model = G6Policy().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=3e-4)
        self.iteration = 0
        if resume:
            state = torch.load(resume, map_location="cpu", weights_only=True)
            if state.get("task") != TASK:
                raise ValueError("Resume requires a G6 PPO checkpoint with optimizer state.")
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.iteration = state["iteration"]
        if is_initialized():
            for param in self.model.parameters():
                torch.distributed.broadcast(param.data, src=0)
        backend = NativeBatch if self.device.type == "cpu" else Batch
        self.env = backend(count, device, seed + self.iteration, random_fraction)
        self.obs = self.env.observe()

    def save(self, folder):
        path = Path(folder) / f"model_{self.iteration}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(task=TASK, iteration=self.iteration, model=self.model.state_dict(),
                        optimizer=self.optimizer.state_dict(), act_dim=29, obs_dim=43), tmp)
        tmp.replace(path)
        return path

    @torch.no_grad()
    def collect(self):
        rows = []
        for _ in range(STEPS):
            dist, value = self.model(self.obs)
            action = dist.sample()
            after, reward, done, ground = self.env.step(action)
            following = self.model.critic(after).squeeze(-1)
            delta = reward + .99 * following.masked_fill(ground, 0) - value
            rows.append((self.obs, action, dist.log_prob(action).sum(-1), value, delta,
                         done, reward, ground))
            ids = torch.where(done)[0]
            if len(ids):
                self.env.reset(ids)
                after = self.env.observe()
            self.obs = after
        obs, actions, logp, values, delta, done, rewards, ground = map(torch.stack, zip(*rows))
        advantages = delta.clone()
        for t in range(STEPS-2, -1, -1):
            advantages[t] += .99 * .95 * advantages[t+1].masked_fill(done[t], 0.)
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        stats = torch.stack((rewards.mean(), done.float().sum(), ground.float().sum()))
        return [v.flatten(0, 1) for v in (obs, actions, logp, returns, advantages)], stats

    def update(self, batch):
        for _ in range(3):
            perm = torch.randperm(len(batch[0]), device=self.device)
            for idx in perm.chunk(MINIBATCHES):
                obs, actions, logp, returns, adv = (x[idx] for x in batch)
                dist, value = self.model(obs)
                ratio = (dist.log_prob(actions).sum(-1) - logp).exp()
                loss = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
                loss += .5 * (value - returns).square().mean() - .001 * dist.entropy().sum(-1).mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if is_initialized():
                    grads = [p.grad for p in self.model.parameters()]
                    flat = torch.cat([g.flatten() for g in grads])
                    all_reduce(flat)
                    flat.div_(get_world_size())
                    for grad, src in zip(grads, flat.split([g.numel() for g in grads])):
                        grad.copy_(src.view_as(grad))
                nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
                self.optimizer.step()
        self.iteration += 1
        return loss.detach()

    def train_step(self):
        start = time.perf_counter()
        batch, stats = self.collect()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        middle = time.perf_counter()
        loss = self.update(batch)
        if is_initialized():
            all_reduce(stats)
            stats[0] /= get_world_size()
        reward, episodes, falls = stats.tolist()
        loss = float(loss)
        end = time.perf_counter()
        return dict(reward=reward, episodes=episodes, falls=falls, loss=loss,
                    collect_s=middle-start, learn_s=end-middle)
