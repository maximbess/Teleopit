---
sidebar_position: 5
---

# Training

Train either the whole-body tracking policy or the independent RL-only ladder policy. The tracking policy can be exported as ONNX for inference.

:::info
For data preparation, see [Dataset Reference](../reference/dataset). For common training issues, see [Training Troubleshooting](../reference/training-troubleshooting).
:::

## Setup

```bash
conda create -n teleopit python=3.10
conda activate teleopit
pip install -e '.[train]'
```

On Linux x86_64 this installs PyTorch 2.7.1 for CUDA 11.8 from the Aliyun wheel mirror, which a CUDA 12.4 driver can run. The default PyPI wheel is CUDA 13 and leaves the GPU unused.

Verify:
```bash
python -c "import train_mimic.tasks; print('training OK')"
```

The motion dataset is required only for `General-Tracking-G1`. Download the
distributed minimal datasets and generate the combined precomputed training
dataset:

```bash
python scripts/setup/download_assets.py --only robots data
python train_mimic/scripts/data/precompute_dataset.py \
    data/datasets --outdir data/datasets_precomputed --jobs 8
```

The RL-only ladder task needs the `robots` asset group but no dataset.

## Training

### Smoke Test

```bash
python train_mimic/scripts/train.py \
    --num_envs 64 \
    --max_iterations 100 \
    --motion_file data/datasets_precomputed
```

### Full Training

```bash
python train_mimic/scripts/train.py \
    --num_envs 4096 \
    --max_iterations 30000 \
    --motion_file data/datasets_precomputed
```

### Multi-GPU

```bash
python train_mimic/scripts/train.py \
    --gpu_ids 0 1 2 3 \
    --num_envs 1024 \
    --max_iterations 30000 \
    --motion_file data/datasets_precomputed
```

### Multi-Node Multi-GPU

Use `torchrun` directly when training across multiple machines:

```bash
torchrun \
    --nnodes=$PET_NNODES \
    --nproc_per_node=$PET_NPROC_PER_NODE \
    --node_rank=$PET_NODE_RANK \
    --master_addr=$PET_MASTER_ADDR \
    --master_port=$PET_MASTER_PORT \
    train_mimic/scripts/train.py \
    --num_envs 1024 \
    --max_iterations 1000 \
    --motion_file data/datasets_precomputed
```

**Notes:**
- `--num_envs` is per-GPU in multi-GPU mode
- `--num_envs` is also per-process in multi-node mode, so total environments scale with `world_size`
- Default logger is TensorBoard. Use `--logger wandb` or `--logger swanlab` to select W&B or SwanLab; the project name defaults to `experiment_name`
- `--motion_file` accepts a precomputed training dataset root directory or a single precomputed `.h5` shard; shard discovery is recursive
- If you only have the minimal distributed shards, first run `python train_mimic/scripts/data/precompute_dataset.py <minimal_dataset> --outdir <precomputed_dataset>` and pass the precomputed output to training.
- Training loads all discovered precomputed motion windows into memory at startup.
- `--max_iterations` means additional iterations; resuming from `model_12000.pt` with `--max_iterations 18000` trains to `model_30000.pt`

## G6 ladder training

The ladder commands use the eight-rung G6 scene and articulated O6 hands.
Install the training dependencies and run from the repository root with
the scene and recording in `docs/g1_o6/one_rung_ascent/`. The default
reset pool uses the refitted poses in `train_mimic/data/g6/mjlab_resets/`.
Run `python -m scripts.g6_fit_poses --set refit` to recheck the bundled
fits and retry unsuccessful archive seeds. To refit a newly generated bank,
add `--seed-dir outputs/g6_poses/static_resets`. The refit writes to
`outputs/g6_poses/mjlab_resets/`, which takes precedence over the bundled fits.

```bash
pip install -e '.[train]'
python train_mimic/scripts/train_ladder.py --device cpu --num_envs 2 --max_iterations 1
python train_mimic/scripts/train_ladder.py --gpu_ids 0 1 --num_envs 4096 --max_iterations 50000
```

The second command launches 4,096 worlds **per GPU**. Check memory and
throughput first with `python train_mimic/scripts/benchmark_ladder_envs.py --device cuda:0`.
Training uses the registered mjlab environment on CPU and CUDA. Each 20 ms
command runs four 5 ms physics steps. The original ladder arm limits apply.
The G6 scene uses elliptic contacts with MULTICCD disabled for mesh margins.
Playback uses native MuJoCo with the same settings. Random reaches sample all
23 archived sources uniformly. Both orientations use symmetric limb
collision meshes. Eleven resets passed a five-second fixed hold in both
orientations and 12 passed a 0.3-second transitional hold, including six
with the right foot lifted. Both checks limit loaded hand and foot drift
to 10 mm. All episodes retain the five-second time limit. Older local
reset manifests from the previous collision model are ignored. The 1 ms archive is kept for replay.
Validate a small GPU run before scaling up.

To profile the simulator on one GPU without a PPO update, run

```bash
python scripts/g6_profile_sim.py --device cuda:0 --num_envs 4096 --warmup 4 --steps 24 --out outputs/g6_profile.json
```

Add `--checkpoint PATH` for deterministic policy actions. Otherwise the probe
uses seeded random actions. Repeat with `--eager-reset` and a different output
path to measure the effect of CUDA graph capture during resets. Timing includes
synchronization and diagnostic counters. Use the environment sweep for training
throughput.

The original ladder RSL-RL runner trains compact normalized actor and critic
temporal CNNs. Both use ten frames of body state and commands plus the eight
rungs in torso coordinates. The critic also receives clean velocity and distance
features. Training adds actor noise and varies friction and torso center of mass
per world. PPO controls 29 joints using the original G1 scales and fixed ladder
pose offsets. The hand controller follows scripted grip
requests. Each reset draws either a random reach (60%) or a demonstration
window (40%). Both streams independently mirror left and right with 50%
probability, including the robot state, hand commands, supports, targets
and weights. The fitter checks both orientations because simulated contact
forces can still differ. Demonstrations span 0.1–3 seconds. Set `--ascent_fraction` to
change the demonstration probability. Both sample types get five seconds
(250 control steps) unless the robot falls or the simulator becomes unstable.
The demonstration window selects the fixed target and times the grip commands.
At reset each of the five demonstration target points receives independent
Gaussian noise with a standard deviation of 5 mm per world axis. The noisy
target stays fixed for the episode. Reset poses and grip timing stay unchanged.
After the window ends, the final hand commands and support assignments persist.

Runs live in `logs/rsl_rl/g6_ladder_rl/`. Each run keeps its latest numbered
checkpoint. Use `--resume PATH` with a G6 temporal-v3 checkpoint to continue
in a new run directory. `--max_iterations` counts additional iterations on resume. Earlier G6 checkpoints support playback only. Welded
checkpoints are incompatible. Use `scripts/visor.sh`
to select a run and a checkpoint, `scripts/visor.sh --manual` to test the hands,
or `scripts/render_video.sh` to record a rollout.

## Export ONNX

```bash
python train_mimic/scripts/save_onnx.py \
    --checkpoint logs/rsl_rl/g1_general_tracking/<run>/model_30000.pt \
    --output track.onnx \
    --history_length 10
```

The exported model is a dual-input ONNX (`obs` + `obs_history`). The inference side expects a 167D dual-input ONNX policy matching the current `velcmd_history` observation.

## Evaluation

### Playback

```bash
python train_mimic/scripts/play.py \
    --checkpoint logs/rsl_rl/g1_general_tracking/<run>/model_30000.pt \
    --motion_file data/datasets_precomputed
```

Play a G6 checkpoint with the existing task name.

```bash
python train_mimic/scripts/play.py --task G1-Ladder-Climb-RL --viewer viser --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_50000.pt
```

### Benchmark

```bash
python train_mimic/scripts/benchmark.py \
    --checkpoint logs/rsl_rl/g1_general_tracking/<run>/model_30000.pt \
    --motion_file data/datasets_precomputed \
    --num_envs 1
```

### Benchmark with Video

```bash
python train_mimic/scripts/benchmark.py \
    --checkpoint logs/rsl_rl/g1_general_tracking/<run>/model_30000.pt \
    --motion_file data/datasets_precomputed \
    --num_envs 1 \
    --video \
    --video_length 600
```

### Ladder Benchmark

Use the dedicated RL-only benchmark to evaluate a ladder checkpoint without
performing another PPO update or loading a motion dataset:

```bash
python train_mimic/scripts/benchmark_ladder.py \
    --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_60000.pt \
    --num_envs 64 \
    --num_eval_steps 5000
```

Reports under `benchmark_results/` include success rate, ground contacts,
timeouts, return, grip capture and swing and stance errors in metres.
`--episode_length_s` defaults to five seconds and applies to both sample types.

Video uses one environment and is saved under `benchmark_results/videos/`:

```bash
python train_mimic/scripts/benchmark_ladder.py \
    --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_60000.pt \
    --num_envs 1 \
    --video \
    --video_length 1000
```

### Ladder Policy Video Only

Use the dedicated recorder when only an MP4 is needed. It does not calculate
benchmark metrics or create text/JSON reports. Recording uses one environment
and stops at the first episode termination or the frame limit, before an
automatic reset can appear in the video:

```bash
python train_mimic/scripts/record_ladder_video.py \
    --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_60000.pt \
    --output ladder.mp4 \
    --frames 1000
```

The recorder uses a fixed world-space overview from the robot's outside face
of the ladder (`azimuth=30`, `elevation=-5`, `distance=4.5`) and aims at the
middle of the climbing face. Unlike torso tracking, this keeps the complete
robot and ladder in frame and prevents the opposite ladder face from blocking
the policy motion. Use `--camera_azimuth`, `--camera_elevation`,
`--camera_distance`, `--camera_lookat X Y Z`, and `--camera_fovy` to override
the default composition.

## Training Architecture

```text
train_mimic/scripts
    -> train_mimic/app.py
    -> tracking and RL-only ladder task configs
    -> mjlab + rsl_rl
```

Key files:
- `train_mimic/app.py` - Shared entry point for train/play/benchmark
- `train_mimic/tasks/tracking/config/env.py` - General-Tracking-G1 and generated ladder env builders
- `train_mimic/tasks/tracking/config/rl.py` - TemporalCNN tracking and ladder PPO configs
- `train_mimic/tasks/tracking/mdp/ladder.py` - Ladder command, grip state, rewards, and success termination
- `train_mimic/tasks/tracking/mdp/commands.py` - Supports `uniform`, `start`, and `rewind` sampling modes. Training defaults to `rewind`; playback/benchmark use `start`.
