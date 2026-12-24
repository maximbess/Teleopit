#!/usr/bin/env python3
"""Rebuild native G6 demonstration windows with fingers, velocities and grip events."""

from __future__ import annotations

import argparse
import json

from train_mimic.tasks.tracking.mdp.g6_windows import DEFAULT_WINDOWS, save_native_windows, load_native_windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_WINDOWS))
    args = parser.parse_args()
    path = save_native_windows(args.out)
    windows = load_native_windows(path)
    print(
        json.dumps(
            {
                "path": str(path),
                "samples": int(windows["qpos"].shape[0]),
                "windows": int(windows["window_start"].shape[0]),
                "qpos": list(windows["qpos"].shape),
                "qvel": list(windows["qvel"].shape),
                "ctrl": list(windows["ctrl"].shape),
                "grip_events": int(np_count(windows["grip_events"])),
            },
            indent=2,
        )
    )


def np_count(events) -> int:
    return int((events != 0).sum())


if __name__ == "__main__":
    main()
