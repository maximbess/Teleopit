"""Rank-zero evaluation snapshots and synchronized live curriculum changes."""
import json
from pathlib import Path
import subprocess
import sys

from train_mimic.tasks.tracking.mdp.g6_curriculum import DEFAULT_MIX, read_mix


class Experiment:
    def __init__(self, args, folder):
        self.folder = folder
        self.interval = args.eval_interval
        self.video = not args.no_eval_video
        self.process = None
        self.mix = None
        self.path = None
        self.use_saved_mix = bool(args.g6_2 and not args.mix and args.resume)
        if args.g6_2:
            self.mix = read_mix(args.mix or DEFAULT_MIX)
            if folder:
                self.path = Path(args.mix) if args.mix else folder / "mix.json"
                if not args.mix and not self.use_saved_mix:
                    self.path.write_text(json.dumps(self.mix, indent=2))
                print(f"G6.2 live mix: {self.path}", flush=True)

    def start(self, runner):
        if self.use_saved_mix:
            self.mix = runner.env.sampler.curriculum.mix
            if self.folder:
                self.path.write_text(json.dumps(self.mix, indent=2))
        self.log_mix(runner.current_learning_iteration)
        self.evaluate(runner, initial=True)
        runner.on_curriculum = self.reload

    def log_mix(self, step):
        if self.folder and self.mix:
            with (self.folder / "mix_history.jsonl").open("a") as f:
                print(json.dumps(dict(step=step, mix=self.mix)), file=f)

    def reload(self, runner, curriculum):
        step = runner.current_learning_iteration
        if step % 50:
            return
        if self.folder:
            try:
                self.mix = read_mix(self.path)
            except (ValueError, OSError) as exc:
                print(f"Ignoring invalid mix at {step}: {exc}", flush=True)
        if runner.is_distributed:
            import torch
            payload = [self.mix]
            torch.distributed.broadcast_object_list(payload, src=0)
            self.mix = payload[0]
        if self.mix != curriculum.mix:
            curriculum.mix = self.mix
            self.log_mix(step)
            print(f"G6.2 mix at {step}: {self.mix}", flush=True)

    def wait(self):
        if self.process is not None:
            if self.process.wait():
                print(f"G6 evaluation failed. See {self.log}", flush=True)
            self.process = None

    def evaluate(self, runner, *, initial=False):
        step = runner.current_learning_iteration
        if not self.folder or not self.interval or (not initial and step % self.interval):
            return
        self.wait()
        out = self.folder / "evaluation"
        out.mkdir(exist_ok=True)
        path = runner.save(out / f"model_{step}.pt")
        self.log = out / f"{step}.log"
        cmd = [sys.executable, str(Path(__file__).resolve().parents[2] / "scripts/g6_eval.py"),
               "--checkpoint", str(path), "--out", str(out)]
        if self.video:
            cmd.append("--video")
        with self.log.open("w") as log:
            self.process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        print(f"G6 evaluation {step} running in {out}", flush=True)
