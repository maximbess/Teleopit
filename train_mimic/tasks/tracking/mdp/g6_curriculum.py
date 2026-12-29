"""G6.2 command families. Only reset poses, not arbitrary edges, are hold-certified."""
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .g6_controller import five_points
from ..pose_bank.g6_validate import write_named_qpos

DEFAULT_MIX = Path(__file__).resolve().parents[3] / "configs/g6_mix.json"
FAMILIES = ("transition", "demo", "random", "hold", "lift")


def read_mix(path):
    mix = json.loads(Path(path).read_text())
    if (not isinstance(mix, dict) or set(mix) != set(FAMILIES)
            or any(type(x) not in (int, float) or not 0 < x <= 1 for x in mix.values())
            or not math.isclose(sum(mix.values()), 1, abs_tol=1e-8)):
        raise ValueError(f"Expected positive shares summing to one for {FAMILIES}")
    return {k: mix[k] for k in FAMILIES}


class Curriculum:
    def __init__(self, sampler, mix, elapsed=0):
        from ..config.g6 import playback_model
        self.s = sampler
        self.mix = mix
        self.elapsed = elapsed
        model = playback_model()
        data = mujoco.MjData(model)
        self.points = {}
        for mirrored, poses in enumerate((sampler.static_poses, sampler.reflected_poses)):
            for i, p in enumerate(poses):
                write_named_qpos(model, data, p["joint_pos"], p["root_pos"], p["root_rot"], p["qvel"])
                self.points[i, bool(mirrored)] = five_points(model, data)
        self.holds = [i for i, p in enumerate(sampler.static_poses) if p["validation_s"] >= 5]
        self.planted = [i for i in self.holds if min(self.rungs(i)) > 0]
        self.edges = []
        for i in self.planted:
            for j in range(len(sampler.static_poses)):
                a, b = self.rungs(i), self.rungs(j)
                changed = np.flatnonzero(a != b)
                if len(changed) != 1 or changed[0] < 2 or b[changed[0]] > 0:
                    continue
                foot = int(changed[0])
                delta = self.points[j, False] - self.points[i, False]
                if (np.linalg.norm(np.delete(delta[:4], foot, axis=0), axis=1).max() <= .03
                        and delta[foot, 2] > .01 and np.linalg.norm(delta[foot]) < .25):
                    self.edges.extend([(i, j, foot), (j, i, foot)])
        if not self.edges:
            raise ValueError("G6.2 requires compatible planted and raised-foot reset poses")

        # Use measured heights, not phase duration. The two lifts differ greatly in length.
        self.lifts = []
        for side, foot in (("left", 2), ("right", 3)):
            phases = sampler.windows["phase"]
            start = int(np.flatnonzero(phases == side + "_foot_lift")[0]) - 1
            stop = int(np.flatnonzero(phases == side + "_foot_land")[0])
            heights = []
            for q in sampler.windows["qpos"][start:stop]:
                data.qpos[:] = q
                mujoco.mj_fwdPosition(model, data)
                heights.append(data.site(side + "_foot").xpos[2])
            rise = np.asarray(heights) - heights[0]
            ends = [start + int(np.flatnonzero(rise >= height)[0])
                    for height in (.03, .05, .08, .10, .15, .20) if rise.max() >= height]
            if not ends:
                raise ValueError(f"No recorded {side} lift")
            self.lifts.append((start, ends))

    def rungs(self, i):
        return np.asarray(self.s.static_poses[i]["actual_rungs_1based"])

    def pose(self, i, mirror, foot=None, end=None, height=None):
        s = self.s
        p = (s.reflected_poses if mirror else s.static_poses)[i]
        if foot is not None and mirror:
            foot = 5 - foot
        target = self.points[i if end is None else end, mirror].copy()
        if height is not None:
            target[foot, 2] += height
        support = tuple(p["actual_rungs_1based"])
        goal = list(support if end is None else
                    (s.reflected_poses if mirror else s.static_poses)[end]["actual_rungs_1based"])
        if height is not None:
            goal[foot] = -1
        latched = [x > 0 for x in support[:2]]
        return dict(stream="random", mirrored=mirror, name=p["name"], source=p["source"],
                    pose=p, support=support, goal_support=goal, latched=latched,
                    grip=[1. if x else -1. for x in latched], weights=np.ones(5),
                    swing=foot, targets=target, offset=np.zeros(3), qpos=None, qvel=None,
                    ctrl=np.asarray(p["ctrl"]))

    def draw(self):
        s, rng = self.s, self.s.rng
        # Keep the mapping explicit for callers supplying an unordered JSON object.
        u = rng.random()
        for family in FAMILIES:
            u -= self.mix[family]
            if u <= 0:
                break
        # Increase maximum height over the first 1,000 additional updates.
        level = min(4, self.elapsed // 250)
        mirror = bool(rng.random() < s.mirror_probability)
        if family == "random":
            sample = s._sample_random()
            sample["weights"][sample["swing"]] = 1.
        elif family == "demo":
            sample = s._sample_demo()
        elif family == "hold":
            sample = self.pose(int(rng.choice(self.holds)), mirror)
        elif family == "lift" and rng.random() < .5:
            height = float(rng.choice((.03, .05, .08, .10, .15, .20)[:2+level]))
            sample = self.pose(int(rng.choice(self.planted)), mirror, int(rng.integers(2, 4)), height=height)
        elif family == "lift":
            start, ends = self.lifts[int(rng.integers(2))]
            sample = s.window(start, int(rng.choice(ends[:2+level])), mirror)
        elif rng.random() < .5:
            i, j, foot = self.edges[int(rng.integers(len(self.edges)))]
            sample = self.pose(i, mirror, foot, j)
        else:
            # Sample intermediate endpoints of actual transfers, including hand actions.
            event = int(rng.choice(s.transfer_events))
            start = max(0, event - int(rng.integers(5, 31)))
            end = min(len(s.intent)-1, event + int(rng.integers(5, 31 + 25*level)))
            sample = s.window(start, end, mirror)
        sample["family"] = family
        return sample
