# G6 implementation and testing notes

The [priority checklist](o6_five_point_rollout.md) is the single execution plan. These notes specify its acceptance tests.

## Reference scene and benchmark

Use dex-hand-exp at 66af2e4, docs/g1_o6/one_rung_ascent, scene.mjb.gz and hand_loads/ascent_commands.npz. The decompressed scene SHA-256 c4b50161e27f5d778c53cfa639e679152095bee61b8be9a3beb256ae7799e09a matches hand_loads/ascent_verification.json. It loaded with MuJoCo 3.8.1. Pin the model and version. Check 29 body plus 12 finger actuators by name and preserve passive couplings. The local neck_o6 XML has only 29 actuators.

Use one G6 builder across fitting, rendering, training and evaluation. Check eight rungs per face, 540 × 80 × 38.1 mm width/depth/thickness, 265 mm vertical pitch, 96.45 mm x pitch on the front, 70° inclination, box rails and rear collisions. Resolve all targets from compiled transforms. Bind each fitted state to its G6 scene, robot and hand-profile hashes. Reject stale files. No ladder selection in the sampler.

Replay the native preparation and 59.52 s ascent using recorded ctrl. Compare support order, contacts, motion and loads against the archive before changing the timestep or backend. Check the batched backend independently. Fix scripts/benchmark_ladder.py accessing rung_progress on BodyPointTargetCommand. Report swing and stance errors, ground contact, release cause and capture instead. Test timeout without success and terminal metrics before reset.

## Physical hand control

Keep five XYZ targets and weights. Use persistent OPEN/GRIP per hand. Decode demonstration −1 as open, +1 as close and 0 as retain previous request, initialized from the recorded grasp. Fit open, approach, close and hold profiles from named motor commands. Drive six servos per hand independently of the actor's 29 body targets. Exclude fingers from the current catch-all action selector. Remove proxy spheres and hand welds. Preserve actual contact and joint coupling.

Define a grasp center on each palm and derive wrist approach orientation from the target rung and hand side. Observe grip request, aperture, relative orientation and estimated grasp confidence. Keep precise simulation forces privileged. Require opposing contacts on the intended rung with low slip and persistence. Check closed-in-air, wrong-rung touch, deliberate opening and loaded retention. Gate retreat on clearance and load transfer on capture. Penalize unintended loss, missed deadlines and slip. Never penalize an instructed opening.

## Adapting the 55 poses

The [inventory](o6_pose_inventory.csv) stores source and candidate indices in LH, RH, LF, RF order. Use zero-based indexing and −1 for free limbs. G6 geometry names and the demonstration's support labels use one-based rung numbers. Translate at the boundary. The seed is a two-hand intent per its documentation despite its original false weld flags. Read the JSON rungs directly because the legacy loader discards them.

**1. Preserve the movement intent.** Extract hand and foot support identities, crossed-arm ordering, lateral side, lifted limbs, clearance direction and torso posture from the description and legacy forward kinematics. Preserve free limbs even when they are close to a rung. Do not copy absolute wrist positions, root pose or joint angles as final commands.

**2. Choose candidate supports.** The original ladder had 14 rungs with 186.67 mm vertical pitch. Forty-one intents exceed the G6 index range. For each source, enumerate supported indices 0–6, reserving index 7 for upward motion. Preserve the signed left–right rung difference within each supported hand pair and foot pair. Require hands above planted feet. For supported limb i define height change in meters as

    d[i] = 0.265 × (candidate[i] + 1) − (2.8 / 15) × (legacy[i] + 1)

Rank by mean squared planted-foot height change plus mean squared change in hand-to-foot vertical separation over all supported hand–foot pairs. Omit the second term when both hands are free. Break ties lexicographically. The CSV contains the first choice only. The seed moves from hands 7, feet 3 to hands 5, feet 2. This is a legacy pose candidate, separate from the recorded demonstration launch. Never remap the native demonstration.

**3. Refit the body.** Use actual G6 contact surfaces, hand profile and foot geometry. Normalize lateral position by usable rail clearance, preserve crossing and verify finger separation. Initialize from the closest verified G6 stance. Solve bounded whole-body IK for the planted feet and palm frames. Regularize toward the source posture. Reconstruct lifted targets relative to adjacent G6 rungs with clearance. Check knees, forearms and fingers along the approach. Keep the runner-up mappings available if the best numerical match fails.

**4. Reuse the generation loop.** Port Fitter, place, run_one and _nudge from local outputs/pose_fit/fit_poses.py and the batch helpers into the tracked tracking/pose_bank package. Use outputs/pose_work for the existing crossed-arm and mirrored fixes. These local scripts are untracked. Update configs/pose_agent_prompt.md, configs/pose_bank.yaml, LadderSim, PoseViewer and scripts/dev/validate_ladder_poses.py to use G6. Retain the legacy workflow as a regression fixture.

Run fit → spawn check → simulate closure and settling → measure residuals → correct → retry. Keep the eight-attempt budget per seed. Adjust palm rotation and depth for missed opposition, thumb timing for collisions, and pelvis or elbow posture for clearance. Recheck all supports each time. Preserve commanded targets separately from settled state. Try alternate wrist seeds and the next ranked mapping, then flag for manual repair. Never relax contact tests to pass. Save each attempt and both ±60° views with close-ups.

**5. Validate after independent restore.** Store named qpos, qvel, motor targets and state, hand profile progress, intended support IDs, measured contacts and any necessary lead-in separately from the legacy JSON glob. Reconstruct contact through simulation. Provisional static gates are 10/10 nominal two-second holds, correct supports, ≤10 mm slip and no ground contact or artificial support. Also test five-second survival and 20 perturbed resets, requiring 18/20 holds for randomized use. Calibrate tolerances against native replay. Classify each source as static, transition-only or rejected, with a reason and artifacts. The eight free-hand single-foot cases need particular scrutiny. Only use a transition after verifying its continuation with velocities and history. Never silently drop or reclassify a failed support.

## Training and speed

- Rebuild native G6 demonstration windows with full finger state, wrist orientation, support changes and signed grip events. Retire the old displacement-only NPZ from physical training. Split by contiguous time blocks with margins before augmentation. Test out-of-order partial resets, stale contact timers, action history, target-change gain spikes and duplicate actuator owners.
- Start with 60% valid random commands and 40% demonstration windows. After coverage checks use 65% fresh random, 15% fresh demonstration, 10% difficult grasp/support and 10% difficult tracking. Within each difficult stream draw 75% random and 25% reference. Keep the 25 cm ball for free reaches. Constrain landing variation to validated capture geometry. Balance hands and phases. Use new on-policy rollouts.
- Prioritize unintended loss, slip, failed clearance and ground contact separately from surviving tracking trials. On stable trials use 40% normalized swing error at 1 s, 30% final error and 30% stance drift. Learn priorities from fresh cases, cap bin probability at four times baseline and fall back to fresh draws for sparse bins. Keep evaluation fixed. Extend the legacy 5 s horizon for complete transfers. The recorded left release-to-neutral period alone is 7.08 s.
- The legacy 50k run logged 2.299 s collecting and 1.805 s learning per update over its final 1,000 updates. Rebaseline on physical G6 with benchmark_ladder_envs.py. Compare the full model against actor 512/256/128 and critic 768/512/256 with temporal channels 128/64/64 and 128/128/64. Keep history and PPO settings fixed first. Use the old checkpoint only for compatible body distillation or legacy comparison.
- Target ≥2× throughput or ≥2× faster time to equal quality. Profile simulator contacts, device synchronization, batched resets, inference and PPO separately. Test three versus five learning epochs and mixed precision only when indicated. Reject speedups from missed contacts or easier tasks. Compare random-only, random plus demonstration, then adaptive sampling at matched source shares and simulator steps. Evaluate finalists with three seeds. Report per-hand release, acquisition, loaded grip, p90 tracking, ground contact and uninterrupted ascent success.
