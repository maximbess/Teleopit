# G6.1 evaluation and G6.2 curriculum

Run from the repository root using the existing G6 training environment.

```bash
python train_mimic/scripts/train_ladder.py --gpu_ids 0 --num_envs 4096 \
  --resume logs/rsl_rl/g6_ladder_rl/2026-12-28_08-34-39_487651/model_14000.pt \
  --max_iterations 2000 --g6_2
```

This adds 2,000 PPO updates and ends at 16k. It retains the temporal-v3 network,
optimizer state, command layout and seven training rewards. The run directory
is new. For a control branch, substitute `--eval_interval 500` for `--g6_2`.
Without either option the original sampler and evaluation behavior apply.

## What to compare

Rank zero saves a baseline and a snapshot at each multiple of 500 updates under
`evaluation/`, independently of normal checkpoint rotation. Each snapshot
uses about 13 MB. The separate evaluator runs native CPU MuJoCo. It writes a
per-case JSON file, a log, TensorBoard events and three MP4 clips. Training
waits for a pending evaluation at the next evaluation or shutdown. Look for
`Eval/` in the evaluation subrun. If GL is unavailable, use `--no_eval_video`.
Metrics are saved before rendering. Set `--eval_interval 0` to disable the suite.

```bash
tensorboard --logdir logs/rsl_rl/g6_ladder_rl
python scripts/g6_eval.py --checkpoint PATH --out outputs/g6_eval/manual --video
```

The 23 three-second cases use five bundled four-contact holds, both 10 cm
lifts from each stance, and eight original or mirrored recording windows.
These are repeatable regression probes. Training uses overlapping poses and
recordings, so this suite cannot establish generalization.

- For each side, compare height, peak height, unload fraction and continuous
  grasp. Lift success requires no fall, every required grasp throughout,
  and at least 8 cm rise with the moving foot unloaded and the other foot
  loaded for at least 90% of the final second. Unloading refers to measured
  load on the assigned rung.
- For holds, compare final-second joint step RMS, maximum joint span and
  worst-point positional jitter. Compare drift separately. Check completion
  before interpreting error or jitter on short episodes.
- For placement, compare assigned-rung contact and final tracking. Success
  requires continuous grasp, completion and loaded placement within 3 cm
  for at least 90% of the final second. Hand and demo cases report endpoint
  tracking and required support retention.

## Changing the training mix

| Family | Share | Sampling |
| --- | ---: | --- |
| transition | 30% | Equal parts compatible pose pairs and clean windows crossing recorded support changes |
| demo | 25% | Existing variable windows with target noise and scripted grip timing |
| random | 20% | Existing ball offsets with full moving-limb weight |
| hold | 15% | No displacement, five-second validated poses only |
| lift | 10% | Equal parts direct vertical commands and recorded lift endpoints chosen by measured rise |

The bundled bank yields 36 directed pairs before mirroring. Both directions
use matching hand and stance rungs with at most 3 cm displacement per retained
contact. The endpoint poses passed their individual hold checks. The edges
and synthetic vertical commands are training attempts without a guarantee of
dynamic feasibility. Recorded windows run forward to preserve hand timing.
The maximum lift increases from 5 to 8, 10, 15 and 20 cm every 250 curriculum
updates. Shorter lifts remain eligible. The Viser viewer reads the saved mix
and curriculum age from a G6.2 checkpoint.

Edit the run's `mix.json` or specify `--mix PATH` for an external live file.
Use five positive shares totaling one. Rank zero checks every 50 updates,
keeps the last valid settings on errors, and broadcasts changes to all ranks.
Updates apply on subsequent resets. See `mix_history.jsonl` and rank-zero
cumulative `G6/draws/` counts. Resuming with `--g6_2` restores the saved mix
and difficulty age. An explicit file overrides the saved shares.

## Performance notes

The December 28 GPU log near iteration 14,706 averaged about 6.25 s collecting
rollouts and 0.88 s learning per update. The warmed local CPU profile of four
worlds and 12 control steps spent 8.82 of 10.24 s in Warp's solver and 0.20 s
in PPO. CPU solver timings do not predict the GPU breakdown. Compare
`G6/collect_s`, `G6/learn_s` and `Perf/total_fps` under matching GPU settings.
To isolate physics, bookkeeping and resets in the standalone Warp probe, run

```bash
python scripts/g6_profile_sim.py --device cuda:0 --num_envs 4096 \
  --checkpoint PATH --warmup 4 --steps 24 --out outputs/g6_profile.json
```

The probe uses the original sampler and diagnostic synchronization. It is
separate from the managed PPO loop. Solver settings and contact limits remain
unchanged for this experiment.
