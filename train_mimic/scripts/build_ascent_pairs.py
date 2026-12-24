"""Compatibility entry point for the G6 demonstration window builder."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from train_mimic.tasks.tracking.mdp.g6_windows import DEFAULT_WINDOWS, save_native_windows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT_WINDOWS)
    parser.add_argument("--ref", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.ref:
        print("Ignoring --ref. G6 uses the local pinned demonstration.")
    print(save_native_windows(args.output))
