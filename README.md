<p align="center">
  <img src="assets/teleopit_logo.jpg" width="80" alt="Teleopit">
</p>

<h1 align="center">Teleopit</h1>

<p align="center">
  Lightweight, extensible whole-body teleoperation framework for humanoid robots.
  <br/>
  Real-time motion retargeting from BVH / Pico 4 VR to Unitree G1, in MuJoCo sim or on real hardware.
</p>

<p align="center">
  <a href="https://BotRunner64.github.io/Teleopit/">Documentation</a> &bull;
  <a href="https://BotRunner64.github.io/Teleopit/zh-Hans/">中文文档</a> &bull;
  <a href="https://BotRunner64.github.io/Teleopit/tutorials/pico-sim2sim">Pico Sim2Sim</a> &bull;
  <a href="https://BotRunner64.github.io/Teleopit/tutorials/pico-sim2real">Pico Sim2Real</a> &bull;
  <a href="https://BotRunner64.github.io/Teleopit/tutorials/training">Training</a>
</p>

---

## Quick Start — Minimal Sim2Sim

**1. Install**

```bash
pip install -e .
```

**2. Download assets**

```bash
pip install modelscope
python scripts/setup/download_assets.py --only robots gmr ckpt bvh
```

The canonical Unitree G1 robot model is downloaded to
`assets/robots/unitree_g1/g1_29dof.xml`. Training, sim2sim, retargeting, and FK
validation all use this same XML.

**3. Run**

```bash
python scripts/run/run_sim.py \
    controller.policy_path=track.onnx \
    input.bvh_file=data/sample_bvh/aiming1_subject1.bvh
```

You should see a MuJoCo viewer with the robot tracking the BVH motion.

To show the simulated D435i RGB camera view, add the explicit `camera` viewer:

```bash
python scripts/run/run_sim.py \
    controller.policy_path=track.onnx \
    input.bvh_file=data/sample_bvh/aiming1_subject1.bvh \
    'viewers=[sim2sim,camera]'
```

For sim2real, viewers are disabled by default. Add `viewers=retarget` to show
the retargeted reference in an optional MuJoCo window.

## Ladder Climbing

See [G6.1 evaluation and G6.2 curriculum](plans/g6_experiment.md) for the
14k resume experiment, fixed tests, videos and live sampling controls.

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

The train extra pins PyTorch 2.7.1 for CUDA 11.8 on Linux x86_64, from the
Aliyun wheel mirror. That wheel runs on a driver whose newest CUDA is 12.4.
A CUDA 13 wheel leaves `torch.cuda` unavailable there, and training falls
back to CPU for automatic device selection. Explicit GPU launches require CUDA. It also pins `warp-lang==1.15.0`. Warp 1.16.0 fails to compile
sensor kernels against `mjlab==1.4.0` / MuJoCo Warp 3.8 (`Referencing
undefined symbol: xmat`), often on a four-process cold start. If an existing
environment has the wrong Warp:

```bash
python -m pip install --force-reinstall "warp-lang==1.15.0"
python -c "import warp as wp; print(wp.__version__)"
```

### Watch a checkpoint

Play one episode in the viewer:

```bash
python train_mimic/scripts/play.py \
    --task G1-Ladder-Climb-RL \
    --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_60000.pt
```

Score a checkpoint without more training. This prints success, failure,
timeout, grip capture, and target errors, and does not need a motion dataset:

```bash
python train_mimic/scripts/benchmark_ladder.py \
    --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_60000.pt \
    --num_envs 64 \
    --num_eval_steps 5000
```

Add `--num_envs 1 --video --video_length 1000` to also write an MP4 under
`benchmark_results/videos/`.

To record only the rollout, with no metrics or report files:

```bash
python train_mimic/scripts/record_ladder_video.py \
    --checkpoint logs/rsl_rl/g6_ladder_rl/<run>/model_60000.pt \
    --output ladder.mp4 \
    --frames 1000
```

The recorder uses one environment and stops at the first fall, timeout, or
`--frames` limit. The camera is a fixed overview of the climbing face.
Change it with `--camera_azimuth`, `--camera_elevation`,
`--camera_distance`, `--camera_lookat X Y Z`, and `--camera_fovy`.

## Pico Motion Recording

Record many Pico clips as training-ready G1 motion NPZ files:

```bash
pip install -e '.[pico4]'
python scripts/run/record_pico_motion.py
```

The recorder starts the Pico receiver and live Retarget viewer before waiting
for clip names, so preview keeps running while the terminal is idle. Enter a
semantic clip name, then use `R` to start, `S` to save, `D` to discard, `N` for
a new name, and `Q` to quit. Saved clips are written to
`data/pico_motion/clips/` using the semantic label in the filename, with no
sidecar JSON.

Merge recorded clips into the standard HDF5 shard dataset:

```bash
python train_mimic/scripts/data/build_dataset.py \
    --spec data/pico_motion/pico_recorded.yaml --force
```

## Sim2Real HDF5 Recording

Pico sim2real can also record manual HDF5 episodes from the real G1:

```bash
pip install -e '.[recording]'
# If you use RealSense video, install pyrealsense2 manually for your platform.
# On Arm machines, prefer conda-forge:
# conda install -c conda-forge pyrealsense2
python scripts/run/run_sim2real.py --config-name sim2real_record \
    controller.policy_path=track.onnx \
    recording.task="walk forward"
```

Recording uses the terminal controls `R` start, `S` save, `D` discard, and `Q`
shutdown. `STANDING`, `MOCAP`, `ARMS`, and paused mocap can be recorded. Saved
episodes are written as `.h5` files under `data/recordings/sim2real_hdf5/episodes/`.
`sim2real_record.yaml` stores camera frames as compressed MP4 sidecar files under
`data/recordings/sim2real_hdf5/videos/` and keeps `frame_index` / `timestamp`
sync metadata in the HDF5 episode. The low-dimensional HDF5 schema records
`observation.state(68)`, `observation.mode(1)`, `action(36)` as the aligned
reference qpos sent to the policy path, and `action.hand(12)` as the latest
LinkerHand left/right 6D pose commands.

## Autoresearch

`autoresearch/` is a file-backed controller for repository tasks. It invokes Cursor CLI, runs the configured validation commands, and commits the result on the `autoresearch` branch. Usage, including task restart and the `cursor-agent` prerequisite, is in [`autoresearch/README.md`](autoresearch/README.md).

```bash
python -m autoresearch.controller new --from-file idea.txt
python -m autoresearch.controller run 0001
python -m autoresearch.controller status
```

## Documentation

Full docs at **[BotRunner64.github.io/Teleopit](https://BotRunner64.github.io/Teleopit/)**, covering installation profiles, all tutorials, configuration reference, and architecture.

## Changelog

### v0.4.0 (2026-06-25)

- Improved Pico realtime control with pico-bridge 0.2.1, `ARMS` mode, armed sim2real mocap entry, and retargeter-preserving pause/arms resets.
- Added optional LinkerHand L6/O6 sim2real control, including Pico gripper input and low-latency L6 `vr_hand_pose`.
- Added manual Pico sim2real HDF5 recording and an interactive Pico motion recorder for training NPZ clips.
- Refined the training data path with minimal HDF5 shards, explicit precompute, rewind sampling, and updated tracking rewards.

### v0.3.0 (2026-05-12)

- Consolidated realtime input around pico-bridge 0.2.0 and removed the old ZMQ/onboard Pico path.
- Unified sim/sim2real reference buffering, resume realignment, and velocity smoothing.
- Added UDP BVH realtime input, online sim config, multi-viewer support, and fixed camera viewing.
- Split sim2real reference/safety runtime modules and updated the G1 MuJoCo camera asset.

### v0.2.0 (2026-04-03)

- Added Pico 4 teleoperation through pico-bridge and the G1 Bridge SDK.
- Added offline playback keyboard controls, Pico sim2sim mode control, and a standalone standing controller.
- Improved realtime mocap buffering/catch-up and upgraded the released model to the 30k checkpoint.

### v0.1.1 (2026-03-28)

- Dataset shard-only refactor
- External asset management (ModelScope), repository slimming

### v0.1.0 (2026-03-25)

- Initial public release: General-Tracking-G1 training, ONNX sim2sim inference, Pico 4 VR teleoperation, Unitree G1 hardware deployment

## License

[Apache 2.0](LICENSE)
