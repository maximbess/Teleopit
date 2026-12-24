#!/usr/bin/env python3
"""Fit and physically validate G6 ladder poses from the 55-intent inventory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_mimic.tasks.tracking.pose_bank.g6_fit import (
    REPRESENTATIVE,
    load_inventory,
    run_sources,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--set",
        choices=("representative", "remaining", "all"),
        default="representative",
    )
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--no-capture", action="store_true")
    args = parser.parse_args()
    inventory = load_inventory()
    if args.source:
        sources = args.source
    elif args.set == "representative":
        sources = list(REPRESENTATIVE)
    elif args.set == "remaining":
        sources = [row["source"] for row in inventory if row["source"] not in REPRESENTATIVE]
    else:
        sources = [row["source"] for row in inventory]
    summary = run_sources(sources, capture=not args.no_capture)
    print(json.dumps({k: summary[k] for k in ("count", "accepted")}, indent=2))


if __name__ == "__main__":
    main()
