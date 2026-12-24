"""Keep reset choices and ascent goals paired across asynchronous resets."""
import numpy as np
import torch


class AscentPairs:
    def __init__(self, path, bank, count, device, probability, noise):
        if not 0 <= probability <= 1 or not 0 <= noise <= .25:
            raise ValueError("Expected ascent fraction in [0,1] and noise in [0,.25] m")
        self.probability = probability
        self.noise = noise
        with np.load(path) as data:
            if data["names"].tolist() != [p.name for p in bank]:
                raise ValueError("Pose bank changed. Rebuild ascent pairs.")
            pose, swing, delta = data["pose"], data["swing"], data["delta"]
            if (pose.ndim != 1 or not len(pose) or swing.shape != pose.shape
                    or delta.shape != (len(pose), 5, 3) or not np.isfinite(delta).all()
                    or pose.min() < 0 or pose.max() >= len(bank)
                    or swing.min() < 0 or swing.max() >= 4):
                raise ValueError("Invalid ascent pairs")
            self.pose = torch.as_tensor(pose, device=device, dtype=torch.long)
            self.swing = torch.as_tensor(swing, device=device, dtype=torch.long)
            self.delta = torch.as_tensor(delta, device=device, dtype=torch.float32)
        self.row = torch.full((count,), -1, device=device, dtype=torch.long)

    def reset(self, ids, random_pose):
        rows = torch.randint(len(self.pose), ids.shape, device=ids.device)
        use = torch.rand(ids.shape, device=ids.device) < self.probability
        self.row[ids] = torch.where(use, rows, -1)
        return torch.where(use, self.pose[rows], random_pose)

    def apply(self, ids, points, targets, weights, swing, sample_ball):
        rows = self.row[ids]
        idx = torch.where(rows >= 0)[0]
        rows = rows[idx]
        limb = self.swing[rows]
        targets[idx] = points[idx] + self.delta[rows]
        if self.noise:
            targets[idx, limb] += sample_ball(len(idx), self.noise, device=ids.device)
        # Preserve the existing distribution of swing and anchor weights.
        old = swing[idx]
        weights[idx, old], weights[idx, limb] = weights[idx, limb], weights[idx, old]
        swing[idx] = limb
