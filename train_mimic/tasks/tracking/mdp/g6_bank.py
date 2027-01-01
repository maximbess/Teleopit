"""Replay five-point targets from the same physical resets."""
from bisect import bisect
import numpy as np
import torch


def reflect(points):
    return np.asarray(points)[[1, 0, 3, 2, 4]] * [1, -1, 1]


def merge(entries, candidates, capacity=512, *, adaptive=False):
    """Canonical (unmirrored) coordinates. Keep distinct movements per reset."""
    rows = list(entries)
    if adaptive:
        initial = mean_score(rows)
        rows = [r if "scores" in r else dict(r, scores=[initial, initial]) for r in rows]
        candidates = [dict(c, scores=[initial, initial]) for c in candidates]
    for candidate in candidates:
        target = np.asarray(candidate["target"])
        for i, old in enumerate(rows):
            if (old["source"] == candidate["source"] and old["active"] == candidate["active"] and
                    np.linalg.norm(target - old["target"], axis=1).max() < .025):
                # Keep the exact command associated with a learned score.
                if not adaptive:
                    rows[i] = dict(candidate, draws=old["draws"])
                break
        else:
            rows.append(dict(candidate, draws=0))
    if adaptive:
        # Keep new commands on ties, including the first legacy checkpoint merge.
        if len(rows) <= capacity:
            return rows
        return sorted(reversed(rows), key=lambda r: max(r["scores"]), reverse=True)[:capacity]
    return sorted(rows, key=priority, reverse=True)[:capacity]


def priority(row):
    return (1 + row["difficulty"]) / (1 + row["draws"]) ** .5


def mean_score(rows):
    scores = [v for row in rows for v in row.get("scores", [])]
    return float(np.mean(scores)) if scores else 0.


class PoseBank:
    def __init__(self, sampler, fraction, seed, *, adaptive=False):
        self.adaptive = adaptive
        self.sampler = sampler
        self.fraction = fraction
        self.rng = np.random.default_rng(seed)
        self.poses = {p["source"]: (p, m) for p, m in
                      zip(sampler.static_poses, sampler.reflected_poses, strict=True)}
        self.draws = 0
        self.install([])

    def install(self, entries, live_ids=None):
        old = self.rows if live_ids is not None else []
        self.rows = [e for e in entries if e["source"] in self.poses]
        if self.adaptive:
            initial = mean_score(self.rows)
            for row in self.rows:
                row.setdefault("scores", [initial, initial])
            if live_ids is not None:
                # A discovery merge can reorder or evict tasks mid-episode.
                def key(row):
                    return row["source"], tuple(row["active"]), np.asarray(row["target"]).tobytes()
                slots = {key(row): i for i, row in enumerate(self.rows)}
                remap = [2*slots[key(r)]+m if key(r) in slots else -1
                         for r in old for m in (0, 1)] + [-1]
                live_ids.copy_(live_ids.new_tensor(remap)[live_ids])
        self.refresh()

    def update_scores(self, ids, advantages, distributed=False):
        """Pool per-transition absolute raw GAE across ranks before one EMA per rollout."""
        if not self.rows:
            return
        ids = ids.flatten()
        values = advantages.flatten().abs()
        valid = (ids >= 0) & values.isfinite()
        sums = values.new_zeros((2, 2 * len(self.rows)))
        sums.scatter_add_(1, ids.clamp_min(0).expand(2, -1),
                          torch.stack((values.masked_fill(~valid, 0), valid.to(values.dtype))))
        if distributed:
            torch.distributed.all_reduce(sums)
        totals, counts = sums.tolist()
        # Legacy checkpoints have no scale for raw GAE. Bootstrap every slot
        # from the first batch so unvisited movements retain ordinary coverage.
        if sum(counts) and not any(max(r["scores"]) for r in self.rows):
            initial = sum(totals) / sum(counts)
            for row in self.rows:
                row["scores"] = [initial, initial]
        for i, n in enumerate(counts):
            if n:
                scores = self.rows[i // 2]["scores"]
                scores[i % 2] = .9 * scores[i % 2] + .1 * totals[i] / n
        self.refresh()

    def refresh(self):
        if self.adaptive and self.rows:
            # Mix 5% uniform coverage into the distribution over oriented tasks.
            p = self.sampler.mirror_probability
            base = np.tile([1-p, p], len(self.rows)) / len(self.rows)
            weights = base * np.asarray([r["scores"] for r in self.rows]).ravel()
            if weights.sum() > 0:
                weights = .95 * weights / weights.sum() + .05 * base
            else:
                weights = base
        else:
            weights = [priority(e) for e in self.rows]
        self.cdf = np.cumsum(weights).tolist()

    def draw(self):
        if not self.rows or self.rng.random() >= self.fraction:
            return None
        if not self.adaptive and self.draws % 128 == 0:
            self.refresh()
        slot = bisect(self.cdf, self.rng.random() * self.cdf[-1])
        row = self.rows[slot // 2 if self.adaptive else slot]
        row["draws"] += 1
        self.draws += 1
        mirrored = bool(slot % 2) if self.adaptive else bool(self.rng.random() < self.sampler.mirror_probability)
        pose = self.poses[row["source"]][mirrored]
        target = np.asarray(row["target"])
        active = row["active"]
        if mirrored:
            target = reflect(target)
            active = [i ^ 1 if i < 4 else i for i in active]
        support = pose["actual_rungs_1based"]
        latched = pose.get("latched", (True, True))
        return dict(stream="random", family="bank", bank_id=slot if self.adaptive else -1,
                    mirrored=mirrored, pose=pose,
                    source=row["source"], name=pose["name"], ctrl=pose["ctrl"],
                    support=support, goal_support=support, latched=latched,
                    grip=[1. if x else -1. for x in latched], weights=np.ones(5),
                    targets=target, swing=active[0] if active else -1,
                    moving=np.isin(np.arange(4), active))
