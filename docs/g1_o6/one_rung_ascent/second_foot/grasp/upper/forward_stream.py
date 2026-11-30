"""Expand a recorded forward-release branch from its shared lower-launch prefix."""

import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parents[1] / 'routes/body/slow_advance/commands.npz'


def expand(case):
    with np.load(PARENT) as parent, np.load(HERE / 'forward_branches.npz') as branches:
        start = int(branches['start_tick'])
        return {
            key: np.concatenate([parent[key][:start], branches[f'{case}_{key}']])
            for key in parent.files
        }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['release', 'wrist'])
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    np.savez_compressed(args.out, **expand(args.case))
