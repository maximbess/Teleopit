"""Replay measured five-point targets from the same verified physical resets."""
from bisect import bisect
import numpy as np


def reflect(points):
    return np.asarray(points)[[1, 0, 3, 2, 4]] * [1, -1, 1]


def merge(entries, candidates, capacity=512):
    """Canonical (unmirrored) coordinates. Keep distinct movements per reset."""
    rows = list(entries)
    for candidate in candidates:
        target = np.asarray(candidate["target"])
        for i, old in enumerate(rows):
            if (old["source"] == candidate["source"] and old["active"] == candidate["active"] and
                    np.linalg.norm(target - old["target"], axis=1).max() < .025):
                rows[i] = dict(candidate, draws=old["draws"])
                break
        else:
            rows.append(dict(candidate, draws=0))
    return sorted(rows, key=priority, reverse=True)[:capacity]


def priority(row):
    return (1 + row["difficulty"]) / (1 + row["draws"]) ** .5


class PoseBank:
    def __init__(self, sampler, fraction, seed):
        self.sampler = sampler
        self.fraction = fraction
        self.rng = np.random.default_rng(seed)
        self.poses = {p["source"]: (p, m) for p, m in
                      zip(sampler.static_poses, sampler.reflected_poses, strict=True)}
        self.draws = 0
        self.install([])

    def install(self, entries):
        self.rows = [e for e in entries if e["source"] in self.poses]
        self.refresh()

    def refresh(self):
        self.cdf = np.cumsum([priority(e) for e in self.rows]).tolist()

    def draw(self):
        if not self.rows or self.rng.random() >= self.fraction:
            return None
        if self.draws % 128 == 0:
            self.refresh()
        row = self.rows[bisect(self.cdf, self.rng.random() * self.cdf[-1])]
        row["draws"] += 1
        self.draws += 1
        mirrored = bool(self.rng.random() < self.sampler.mirror_probability)
        pose = self.poses[row["source"]][mirrored]
        target = np.asarray(row["target"])
        active = row["active"]
        if mirrored:
            target = reflect(target)
            active = [i ^ 1 if i < 4 else i for i in active]
        support = pose["actual_rungs_1based"]
        latched = pose.get("latched", (True, True))
        return dict(stream="random", family="bank", mirrored=mirrored, pose=pose,
                    source=row["source"], name=pose["name"], ctrl=pose["ctrl"],
                    support=support, goal_support=support, latched=latched,
                    grip=[1. if x else -1. for x in latched], weights=np.ones(5),
                    targets=target, swing=active[0] if active else -1,
                    moving=np.isin(np.arange(4), active))
