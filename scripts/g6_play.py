#!/usr/bin/env python3
"""Play a short physical G6 hold, optional opening, and record the outcome."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from teleopit.sim.g1_o6_support.hand_profiles import OPEN_REQUEST
from train_mimic.tasks.tracking.mdp.g6_controller import G6ClimbEnv

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--open-right", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/g6_play/hold.json")
    args = parser.parse_args()
    env = G6ClimbEnv(episode_length_s=max(args.steps * 0.02, 0.02))
    env.reset()
    last = None
    for step in range(args.steps):
        action = env.hold_action()
        if args.open_right and step >= 10:
            action[30] = OPEN_REQUEST
        _obs, reward, done, info = env.step(action)
        last = {
            "step": step,
            "reward": reward,
            "done": done,
            "capture": info["capture"],
            "success": info["success"],
            "grasp": _obs["grasp"].tolist(),
            "requested_open": info["requested_open"].tolist(),
        }
        if done:
            break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(last, indent=2) + "\n")
    print(json.dumps(last, indent=2))


if __name__ == "__main__":
    main()
