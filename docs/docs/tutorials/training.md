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
reset pool contains 23 validated poses. A generated manifest in
`outputs/g6_poses/static_resets/` takes precedence.

```bash
pip install -e '.[train]'
python train_mimic/scripts/train_ladder.py --device cpu --num_envs 2 --max_iterations 1
python train_mimic/scripts/train_ladder.py --gpu_ids 0 1 --num_envs 4096 --max_iterations 50000
```

The second command launches 4,096 worlds **per GPU**. Check memory and
throughput first with `python train_mimic/scripts/benchmark_ladder_envs.py --device cuda:0`.
CPU runs use native MuJoCo. CUDA runs use MuJoCo Warp with MULTICCD disabled
for compatibility with the scene's mesh margins. Validate a small GPU run
before scaling up.

PPO commands 29 body residuals. The hand controller follows scripted grip
requests. Each reset draws either a random reach (60%) or a demonstration
window (40%). Demonstrations span 0.1–3 seconds, with a 50% chance of
mirroring both endpoints and hand commands. Set `--ascent_fraction` to
change the demonstration probability.

Runs live in `logs/rsl_rl/g6_ladder_rl/`. Use `--resume PATH` with a G6 PPO
checkpoint. Welded checkpoints are incompatible. Use `scripts/visor.sh`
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
Random reaches use `--episode_length_s`. Demonstrations use the sampled deadline.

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
