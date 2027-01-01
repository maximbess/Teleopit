"""One asynchronous CPU tester per training run, with synchronized PPO replay."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from train_mimic.tasks.tracking.mdp.g6_bank import PoseBank, merge
from train_mimic.tasks.tracking.rl.g6_ppo import LAYOUT, TASK


class Exploration:
    def __init__(self, args, folder, trainer, seed):
        self.folder = folder / "exploration" if folder else None
        self.interval = args.probe_interval
        self.agent = args.g6_5
        self.discover = args.g6_3 or self.agent
        self.count = args.probe_count
        self.max_rounds = args.probe_max_rounds
        # Keep the simulation allowance separate from long reasoning requests.
        self.worker_timeout = 900 + (300 * self.max_rounds if self.agent else 0)
        self.seed = seed
        self.process = None
        self.first = trainer.current_learning_iteration
        self.bank = PoseBank(trainer.env.sampler, args.bank_fraction if args.g6_4 or args.g6_6 else 0.,
                             seed + self.first, adaptive=args.g6_6)
        if args.g6_6:
            trainer.env.bank_history = []

            def on_returns(storage):
                # RSL-RL may already have normalized storage.advantages.
                ids = torch.stack(trainer.env.bank_history)
                trainer.env.bank_history.clear()
                self.bank.update_scores(ids, storage.returns - storage.values, trainer.is_distributed)

            trainer.on_returns = on_returns
        trainer.env.sampler.bank = self.bank
        state = trainer.exploration_state
        self.bank.install(state.get("rows", []))
        self.results = state.get("results", [])
        trainer.exploration_state = dict(rows=self.bank.rows, results=self.results)
        trainer.on_exploration = self.update
        if self.folder:
            self.folder.mkdir(exist_ok=True)
            print(f"G6 pose bank: {len(self.bank.rows)} entries, replay {self.bank.fraction:.0%}", flush=True)
            if self.discover:
                self.launch(trainer, self.first)

    def launch(self, trainer, step):
        self.step = step
        torch.save(dict(infos=dict(task=TASK, layout=LAYOUT),
                        actor_state_dict=trainer.alg.actor.state_dict()), self.folder / "actor.pt")
        (self.folder / "input.json").write_text(json.dumps(trainer.exploration_state))
        cmd = [sys.executable, "-m", "train_mimic.scripts.g6_discover", str(self.folder),
               str(step), str(self.count), str(self.seed+step)]
        if self.bank.adaptive:
            cmd.append("--requested")
        if self.agent:
            cmd.extend(["--agent", "--max-rounds", str(self.max_rounds)])
        with (self.folder / f"{step}.log").open("w") as log:
            self.process = subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[2],
                                            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"),
                                            stdout=log, stderr=subprocess.STDOUT)
        self.started = time.monotonic()

    def close(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None

    def poll(self):
        if self.process is None:
            return None
        status = self.process.poll()
        if status is None:
            if time.monotonic()-self.started > self.worker_timeout:
                self.close()
                print("G6 movement tests timed out", flush=True)
            return None
        self.process = None
        if status:
            print(f"G6 movement tests failed, see {self.folder}/{self.step}.log", flush=True)
            return None
        return json.loads((self.folder / f"{self.step}.json").read_text())

    def update(self, trainer, step, total):
        metrics = {"bank/size": len(self.bank.rows), "bank/draws": self.bank.draws}
        if self.bank.adaptive and self.bank.rows:
            scores = [v for row in self.bank.rows for v in row["scores"]]
            metrics.update({"bank/mean_priority": sum(scores)/len(scores),
                            "bank/max_priority": max(scores)})
        if not self.discover:
            return metrics
        due = (step-self.first) % self.interval == 0
        if trainer.is_distributed and not due and step % 10 and step != total:
            return metrics
        update = self.poll() if self.folder else None
        # Only rank zero prunes. Per-rank sampling counts can differ.
        if update is not None:
            update["rows"] = merge(self.bank.rows, update.pop("candidates"), adaptive=self.bank.adaptive)
        if trainer.is_distributed:
            data = [update]
            torch.distributed.broadcast_object_list(data, src=0)
            update = data[0]
        if update is not None:
            self.results = update["results"]
            self.bank.install(update["rows"], trainer.env.samples.bank_ids if self.bank.adaptive else None)
            accepted = sum(x["accepted"] for x in self.results)
            trainer.exploration_state = dict(rows=self.bank.rows, results=self.results)
            metrics.update({"bank/size": len(self.bank.rows),
                            "bank/accepted": accepted,
                            "bank/hard_found": update.get("hard_count", 0),
                            "bank/agent_calls": update.get("agent_calls", 0),
                            "bank/agent_tests": sum(x["origin"] == "agent" for x in self.results)})
            usage = [call["usage"] for call in update.get("api_usage", [])]
            if usage and len(usage) == update["agent_calls"]:
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    if all(row and key in row for row in usage):
                        metrics[f"bank/{key}"] = sum(row[key] for row in usage)
                details = [(row or {}).get("completion_tokens_details") or {} for row in usage]
                if all("reasoning_tokens" in row for row in details):
                    metrics["bank/reasoning_tokens"] = sum(row["reasoning_tokens"] for row in details)
            if self.folder:
                path = self.folder / "bank.json"
                path.with_suffix(".tmp").write_text(json.dumps(trainer.exploration_state))
                path.with_suffix(".tmp").replace(path)
                if self.agent:
                    print(f"DeepSeek found {update['hard_count']} hard movements "
                          f"in {update['agent_calls']} calls ({update['stop']})", flush=True)
                print(f"G6 tested {len(self.results)} movements, accepted {accepted}, "
                      f"bank size {len(self.bank.rows)}", flush=True)
        if self.folder and due and step < total and self.process is None:
            self.launch(trainer, step)
        return metrics
