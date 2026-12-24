# G6 five-point progress

## Verification and fixes — current status

This section supersedes the original milestone notes below.

### G6 launch migration

```bash
python train_mimic/scripts/train_ladder.py --gpu_ids 0 1 --num_envs 4096 --max_iterations 50000
```

- The existing ladder commands select the eight-rung G6 scene. The welded mjlab registration has been removed. Historical checkpoints remain on disk and cannot be resumed with G6.
- Each GPU gets 4,096 worlds. The run directory under `logs/rsl_rl/g6_ladder_rl/` includes `g6.json` for Viser and the MP4 picker. Custom experiment directories work with the same marker. The sync script downloads it alongside the selected model.
- CPU smoke checks covered two environments, a PPO update, optimizer resume, benchmark reports, the throughput sweep and three MP4 frames. No CUDA hardware was available for multi-GPU, memory or throughput validation.
- **Known simulator difference.** MuJoCo Warp 3.8 requires MULTICCD off for the scene's nonzero mesh margins. Across six seeded resets, native and Warp five-point observations and finger commands agreed within 3e-7. Four of twelve hand grasp flags differed. The native classifier applied directly to Warp contact rows agreed with the batched classifier on all twelve hands. Warp missed some digit contacts that native MuJoCo reported. Native evaluation remains the physical reference. Check reset stability and grip transfer on GPU before scaling.
- Bundled static resets in `train_mimic/data/g6/static_resets/` and the source recording in `docs/g1_o6/one_rung_ascent/` allow training without generated output files. Local generated pools override the bundled defaults.

### Physical validation

- [Controller reset audit](g6_reset_audit.csv) ran one two-second zero-residual hold per accepted snapshot. Before the fix, 9/23 reached the deadline without ground contact and matched both terminal contact masks. Four fell. Using the saved actuator targets instead of the launch preload produced 23/23 with zero falls. This checks support identity at the end. Repeated perturbation trials and continuous slip checks are still needed. The other 32 source intents remain rejected.
- A one-meter foot miss previously scored success at timeout. Success now requires the assigned supports, requested hand state and active targets within 3 cm for five consecutive 20 ms ticks. These are provisional tolerances. Grip capture is reported separately.
- The physical controller uses native MuJoCo on CPU and batched MuJoCo Warp on CUDA. PPO outputs 29 body residuals. The 31-element manual interface also carries two grip commands. Demonstrations track phase changes, requested grips and source/destination rungs within each window. Random reaches exclude grasped hands. Multi-GPU validation and adaptive priorities remain pending.
- The physical pose publication step now builds a manifest from accepted result files. Static resets read only listed snapshots and verify scene identity. A full refit of all rejected poses has not been run since these changes.
- The replay now defaults to continuous preparation, with initial COM captured before ascent. Independent verification of the resulting 59.52 s recording reproduced qpos, qvel and vertical forces with zero maximum disagreement. **Physical verdict FAIL** on this Apple ARM host. The initial qpos and qvel residuals were 1.25e-5 and 0.00226, and the first runner failure was left-foot support at 6.767 s. The continuous run did not retain both terminal grasps. The previous archived-launch comparison is still available via `--archive-launch`. It held both hands at the end but failed transfer checks at 9.593 s. Neither result establishes a successful reproduction of the original ascent. No physical threshold was relaxed.
- The scripted hand trial passed both hands with recorded body commands. The ten equality constraints are joint couplings, with zero welds.

Current commands from the repository root, using the teleopit environment:

```bash
export PYTHONPATH=. MPLCONFIGDIR=outputs/mpl
python -m pytest -q tests/test_g6*.py tests/test_benchmark_ladder.py tests/test_body_targets.py tests/test_ascent_pairs.py
python scripts/g6_replay_ascent.py --out outputs/g6_continuous
python scripts/g1_o6_ascent_native_verify.py outputs/g6_continuous --out outputs/g6_continuous_check
python scripts/g6_train.py --iterations 6 --horizon 64 --out outputs/g6_train/verified_smoke.json
```

## Original implementation notes

## Milestone 1 — Reproduce the reference

Pinned the archived G6 scene and launch fixture.

- Scene SHA-256 `c4b50161e27f5d778c53cfa639e679152095bee61b8be9a3beb256ae7799e09a`
- Launch SHA-256 `c8aba967384de3501016475418f754bae7e268d8feaeeb9d9d27b88ec7da51b6`
- MuJoCo 3.8.1, 41 actuators, 58 nq, 10 finger couplings, 1 ms timestep
- Compiled G6 ladder hash matches the archive. Eight rungs per face, both faces collide.

Commands:

```bash
PYTHONPATH=. MPLCONFIGDIR=outputs/mpl /opt/anaconda3/envs/teleopit/bin/python -m pytest tests/test_g6_scene.py tests/test_benchmark_ladder.py tests/test_body_targets.py -q
PYTHONPATH=. MPLCONFIGDIR=outputs/mpl /opt/anaconda3/envs/teleopit/bin/python scripts/g6_replay_ascent.py --archive-launch --out outputs/g1_o6/hand_load_ascent
PYTHONPATH=. MPLCONFIGDIR=outputs/mpl /opt/anaconda3/envs/teleopit/bin/python train_mimic/scripts/benchmark_ladder.py --checkpoint logs/rsl_rl/g1_ladder_rl/2026-12-02_17-45-41/model_50000.pt --num_envs 1 --num_eval_steps 250 --warmup_steps 0 --episode_length_s 5 --device cpu --output_dir outputs/g6_baseline
```

Preparation on this Apple ARM host is close but not bit-exact: qpos residual `1.25e-5`, qvel residual `0.00226`. The ascent starts from the archived launch state.

The recorded-control replay ran the full 59.52 s and finished in `final_hold` with both grasps held for the last two seconds. Terminal mean Fz was `[4.294, 1.087, 119.207, 209.750]` N against the archive `[4.137, 0.957, 118.459, 210.784]` N. Command-rate qpos max error was `0.123`. TransferGates first failed at 9.593 s because the left pinky contact dropped for one native sample; later grasp checks also flickered. Artifacts: `outputs/g1_o6/hand_load_ascent/baseline.json`.

The five-point benchmark no longer reads `rung_progress` or a success termination. It snapshots swing error, stance error, ground contact, capture and release cause before reset. A 250-step CPU eval of `model_50000.pt` on the legacy welded task completed one episode: ground-contact failure at 30 steps, terminal capture 0, release cause 2, 21.95 env steps/s. Artifacts: `outputs/g6_baseline/`.

This Mac has no CUDA. Full PPO is not scheduled here.

## Milestone 2 — Physical grip on one stance

Fitted named open, approach, close and hold trajectories from the archived ascent. `PersistentGrip` plays those trajectories at the recorded 1 rad/s command rate. HOLD freezes the current finger command.

Command:

```bash
PYTHONPATH=. MPLCONFIGDIR=outputs/mpl /opt/anaconda3/envs/teleopit/bin/python scripts/g6_grip_trial.py --out outputs/g1_o6/grip_trial
PYTHONPATH=. /opt/anaconda3/envs/teleopit/bin/python -m pytest tests/test_g6_grip.py -q
```

From the native stance, both hands passed hold, opening, 5 mm clearance, closed-in-air, capture, 1 s load transfer and release. Capture Fz was left/right `[12.74, 8.57, 145.89, 167.63]` N after the right-hand transfer and `[7.78, 8.71, 137.58, 181.75]` N after the left-hand transfer. The ten joint couplings were active. No hand welds were present. Artifacts: `outputs/g1_o6/grip_trial/`.

## Milestone 3 — Five representative poses

Fitted the seed and four representative intents from the verified launch stance. Each accepted pose was restored independently and held for two seconds with the intended contacts, slip at most 10 mm, and no ground or unintended contact.

Command:

```bash
PYTHONPATH=. MPLCONFIGDIR=outputs/mpl /opt/anaconda3/envs/teleopit/bin/python scripts/g6_fit_poses.py --set representative
PYTHONPATH=. /opt/anaconda3/envs/teleopit/bin/python -m pytest tests/test_g6_poses.py tests/test_g6_grip.py tests/test_g6_scene.py -q
```

| Intent | Actual supports LH,RH,LF,RF | Result |
| --- | --- | --- |
| seed | 7, 7, 2, 2 | static hold |
| crossed, left hand on the right side | 7, 7, 2, 2 | static hold; left palm y = -0.024 m; 5 s hold also passed |
| one free hand | 7, -1, 2, 2 | static hold |
| right foot lifted | 7, 7, 2, -1 | static hold |
| both hands free | -1, -1, 2, 2 | static hold; hands stay off the rungs |

Candidate CSV mappings were 6/6/3/3, 7/7/4/4 and nearby free-limb variants. The accepted resets keep the verified launch heights, with the free or crossed limb moved by a physical continuation. The both-hands-free pose leans the torso in and opens both hands; the arms remain raised rather than hanging beside the hips. Artifacts: `outputs/g6_poses/`.

## Milestone 4 — Remaining 50 intents

Ran the same continuation-and-hold loop on the other 50 inventory sources and recorded every outcome. A pose is static only after an independent two-second restore with the intended contacts, slip at most 10 mm, no ground or unintended contact, and the movement intent preserved: crossed palms on the named side, lifted feet clear of the planted foot, staggered supports when the candidate mapping is staggered, and the requested torso turn or upright pitch.

Command:

```bash
PYTHONPATH=. MPLCONFIGDIR=outputs/mpl /opt/anaconda3/envs/teleopit/bin/python scripts/g6_fit_poses.py --set all
PYTHONPATH=. /opt/anaconda3/envs/teleopit/bin/python -m pytest tests/test_g6_poses.py tests/test_g6_grip.py tests/test_g6_scene.py -q
```

All 55 sources are recorded in `outputs/g6_poses/inventory_outcomes.json`: 23 static resets and 32 rejected. The static pool is `outputs/g6_poses/static_resets/`. Accepted families include the seed, both crossed free-hand poses, planted both-hands stances including chest turn and upright, planted hands-free stances, one-free-hand stances, right-foot lifts, and the native upper stance on rungs 8/8/3/3.

Rejected families, with the measured reason:

- Left-foot lifts: native left-lift frames and a slow lift from the staggered stance lose the right-hand grasp or pick up unintended contacts.
- Hands-free plus a lifted foot, and crossed arms plus a lifted foot: the continuation falls or loses both grasps.
- One-side crosses and other staggered-hand mappings: the crossed or staggered grasp does not keep the candidate left-right rung difference.
- One free hand plus a lifted foot: releasing the support hand from the right-foot lift drops the remaining grasp.

No rejected pose was admitted to the static pool. Transition windows were not admitted: the left-foot native frames do not survive an independent two-second hold.

## Milestone 5 — Physical G6 controller

Connected five point targets, persistent OPEN/GRIP requests, measured grasp and load, tracking reward, and partial resets on the archived G6 model. Finger servos stay outside the 29 body actions. A requested opening is allowed and is not scored as an unintended release. Capture requires both measured grasps and loads. A closed hand that is not grasping cannot score as success. Timeout and ground contact end the episode. Reset clears grasp history and contact age.

Native demonstration windows keep qpos, qvel, 41-actuator ctrl, support, phase and signed grip events, split into contiguous 1.0 s blocks with a 0.2 s margin.

Commands:

```bash
PYTHONPATH=. MPLCONFIGDIR=outputs/mpl /opt/anaconda3/envs/teleopit/bin/python scripts/g6_build_windows.py
PYTHONPATH=. /opt/anaconda3/envs/teleopit/bin/python -m pytest tests/test_g6_controller.py -q
PYTHONPATH=. MPLCONFIGDIR=outputs/mpl /opt/anaconda3/envs/teleopit/bin/python scripts/g6_play.py --steps 100
PYTHONPATH=. MPLCONFIGDIR=outputs/mpl /opt/anaconda3/envs/teleopit/bin/python scripts/g6_play.py --steps 80 --open-right
```

A 2.0 s hold from the launch stance kept both grasps and scored success. Opening the right hand left the left grasp in place, dropped capture to 0, and did not score success. The legacy welded `G1-Ladder-Climb-RL` task is unchanged. The batched mjlab G6 task is not registered: the archived scene has 41 actuators and the current ladder robot cfg is the 29-DoF welded G1. Artifacts: `outputs/g6_windows/`, `outputs/g6_play/`.

## Milestone 6 — Local throughput

```bash
PYTHONPATH=. MPLCONFIGDIR=outputs/mpl /opt/anaconda3/envs/teleopit/bin/python scripts/g6_benchmark.py
```

On this CPU the physical G6 env ran 200 hold steps at 245 env steps/s. A compact actor 512/256/128 inferred 7.1× faster than the full ladder actor widths and learned 6.6× faster on a dummy batch. Time-to-quality is unmeasured: this Mac has no CUDA, so PPO was not run. Artifacts: `outputs/g6_benchmark/report.json`.

## Milestone 7 — Training

A six-iteration CPU smoke run completed 384 steps across both random and demonstration streams. This checks PPO execution only. Batched GPU PPO, adaptive sampling and learned ascent evaluation remain open.

## Same-rung grip and viewer checks

Run `scripts/visor.sh` for G6 run and checkpoint selection. Use `--list` to inspect runs or `--manual` to operate each hand. Welded policies require their historical code revision.

The stationary left hand missed reacquisition when it used the transfer trajectory from a different rung. A same-rung close now returns to the saved pose's finger command through the rate limiter. Native demonstration windows retain their own profiles. From the launch stance, tested each hand separately with a single Open request, 0.6, 1.3 or 2.2 s of waiting, then a single Grip request and 3 s of waiting. In all six cases the requested hand lost grasp and both ended grasped and loaded. Opening the fingers alone did not always unload or clear the rung. One right-hand test temporarily lost the other grasp. This is not a guarantee of stable support throughout a transfer.

The manual viewer displays desired grip, measured grasp and load separately. It holds the body command fixed and does not move the wrist away from the rung. Reset before testing the other hand. Use the scripted trial for approach, clearance and load-transfer tests.

## Variable trajectory sampling

G6 training and sample playback now draw from all 2,977 recorded frames instead of the 49 fixed archive windows. At 50 Hz, choose a lookahead of 5–12, 13–24, 25–49, 50–99 or 100–150 steps with probabilities 20%, 25%, 30%, 20% and 5%. Choose a uniform valid start for that duration on 75% of demonstration draws. For the other 25% pick a left or right release, retreat, approach or close boundary and draw a start placing that transition strictly inside the interval. The demonstration deadline is the target frame. The five XYZ targets remain fixed and grip commands follow the recorded phases. The 60% random and 40% demonstration reset probabilities remain unchanged. No archive rebuild required.

The eight sampling tests passed, including 10,000 distribution draws and a demonstration beyond the random two-second deadline. The CPU smoke run completed 640 steps. Overlapping training samples from this recording are not independent evaluation data.
