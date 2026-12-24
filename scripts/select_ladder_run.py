"""Select a run before loading its matching simulator and network."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs/rsl_rl"
G6 = ROOT / "outputs/g6_train"


def runs():
    groups = {}
    for config in sorted(LOGS.rglob("g6.json"), reverse=True):
        folder = config.parent
        paths = sorted((p for p in folder.glob("model_*.pt") if p.stem[6:].isdigit()),
                       key=lambda p: int(p.stem[6:]), reverse=True)
        if paths:
            groups[str(folder.relative_to(LOGS))] = paths
    for path in sorted(G6.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
        groups["smoke/" + str(path.relative_to(G6))] = [path]
    return groups


def choose(label, options):
    for i, option in enumerate(options, 1):
        print(f"{i:3}) {option}")
    try:
        number = int(input(f"{label} [1-{len(options)}]: "))
        if 1 <= number <= len(options):
            return number - 1
    except (EOFError, ValueError):
        pass
    raise SystemExit("Invalid selection. Use --checkpoint PATH for non-interactive playback.")


def command(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="run CPU PPO with Viser")
    modes.add_argument("--g6", action="store_true", help="select a G6 run")
    modes.add_argument("--legacy", action="store_true", help=argparse.SUPPRESS)
    modes.add_argument("--manual", action="store_true")
    modes.add_argument("--record", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--list", action="store_true", help="list available runs and exit")
    args, extra = parser.parse_known_args(argv)
    if args.smoke:
        if args.checkpoint:
            parser.error("--smoke starts a new training run")
        return ["scripts/g6_train.py", "--viser", "--keep-open", *extra]
    path = args.checkpoint
    viewer = "scripts/g6_view_train.py"
    if args.manual:
        if path:
            parser.error("--manual cannot use a checkpoint")
        return [viewer, "--manual", *extra]
    if path:
        if not path.is_file():
            parser.error(f"Missing checkpoint: {path}")
    else:
        groups = runs()
        labels = [f"{name} ({len(paths)} checkpoints)" for name, paths in groups.items()]
        if args.list:
            print("\n".join(labels))
            return None
        if not args.record:
            labels.append("Native G6 stance — manual grip test")
        if not labels:
            parser.error("No G6 runs found. Train or sync a run first.")
        idx = choose("Choose a run", labels)
        if idx == len(groups):
            return [viewer, "--manual", *extra]
        paths = list(groups.values())[idx]
        path = paths[choose("Choose a checkpoint", [p.name for p in paths])] if len(paths) > 1 else paths[0]
    script = "train_mimic/scripts/record_ladder_video.py" if args.record else viewer
    return [script, "--checkpoint", str(path), *extra]


if __name__ == "__main__":
    selected = command(sys.argv[1:])
    if selected:
        print("Launching", *selected, flush=True)
        os.execv(sys.executable, [sys.executable, *selected])
