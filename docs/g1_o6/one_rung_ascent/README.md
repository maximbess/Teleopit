# G1 one-rung ascent with O6 hands

The finger-limit experiment measures right-thumb travel and the full contact force on the left little finger throughout a floating ascent. The little finger stayed below 25 N in the published run. The report gives the remaining thumb overextension, the four final support loads and the command for Viser. [Replay](finger_limits/ascent.mp4) · [Force and joint measurements](finger_limits/README.md)

The revised **59.520 s unassisted ascent** reached hands 8 and feet 3. Right wrist yaw saturation fell from 794 ms to zero. The terminal mean reactions were 4.14/0.96 N at the left/right hands and 118.46/210.78 N at the left/right feet. [Revised replay](hand_loads/ascent.mp4) · [Wrist limits and all four loads](hand_loads/README.md)

**The floating G1 completed one unassisted rung ascent.** Both feet moved from 2 to 3, then both O6 hands moved from 7 to 8. The 58.040 s lower-launch replay passed every transfer and the two-second terminal hold. The left thumb maintained at least 5.18 N of normal force throughout the right-hand transfer. A second lower-launch controller also passed. [Watch the complete physics replay](second_foot/grasp/raised_reach/ascent.mp4) · [Four loads, verification and Viser command](second_foot/grasp/raised_reach/README.md)

The 76.60 s whole-body **kinematic reference passes**. The right foot and left foot advance from rung 2 to rung 3, then the right hand and left hand regrasp on rung 8. The terminal four-contact stance lasts 3.00 s. An independent checker reconstructs all 76,601 poses at 1 ms resolution. A static force solution exists at every 20 ms command. [Replay with both hand close-ups](replay.mp4) · [Kinematic check](kinematic_check.json) · [Static force audit](screen.json)

## Measured native runs

| Initialization and measured interval | Left hand (N) | Right hand (N) | Left foot (N) | Right foot (N) |
| --- | ---: | ---: | ---: | ---: |
| Reduced hand loads, final 2 s mean of the revised replay | **4.14** | **0.96** | **118.46** | **210.78** |
| Original unassisted ascent, final 2 s mean of the published replay | **5.53** | **−0.01** | **121.66** | **207.12** |
| Second completed unassisted ascent, final 2 s mean | 11.01 | 8.30 | 140.15 | 174.90 |
| Measured launch, right foot on 3 and left still on 2, final 0.5 s mean of the unloading run | 2.25 | 10.39 | 48.92 | 272.77 |
| Measured launch, left foot airborne after the right-foot transfer, last 1 ms sample at 18.159 s | 7.35 | 2.62 | 0.00 | 298.39 |
| Measured launch, left foot in traverse, last 1 ms sample at 18.819 s | 4.53 | 9.58 | 0.00 | 320.11 |
| Measured launch, both hands on 7 and right foot on 3, last video sample at 19.559 s | 9.38 | 3.75 | 0.00 | 348.87 |
| Same run, mean over the last 0.500 s of left-foot traverse | 14.34 | 6.91 | 0.00 | 319.75 |
| Measured launch, elevated forward reach, last valid 1 ms sample at 21.824 s | 10.97 | 5.89 | 0.00 | 321.34 |
| Measured lower launch, both hands on 7 and both feet on 3, final 2 s mean | **6.97** | **8.27** | **31.93** | **287.15** |
| Independent elevated start, both hands on 8 and feet on 3, final 2 s mean of the last-hand trial | 7.49 | 1.78 | 210.86 | 114.22 |
| Independent elevated start, both hands on 8 and feet on 3, final 2 s mean of the original upper-hand trial | 6.17 | 3.22 | 152.46 | 172.48 |

The archived 19.560 s control used bounded waist, leg, wrist and finger commands. The right foot accepted rung 3 at 10.125 s. The left sole cleared every eligible surface by at least 5 mm for the last 1.733 s and ended 94.59 mm below the planted sole. The pelvis rose 67.10 mm and the center of mass rose 92.10 mm against the required 265 mm. Independent reintegration reproduced all 19,560 measured states and reactions, and verified zero assistance on 26,560 steps including launch preparation. [Full independent check](left_foot_liftoff/whole_body/verification.json) · [First lost contact](left_foot_liftoff/whole_body/endpoint_hold.json)

In the earlier 18.820 s trial, the left foot was airborne for the last 1.060 s. It stayed at least 5 mm clear for 0.993 s, including the entire 0.880 s commanded traverse. Minimum traverse clearance was 12.48 mm and the final clearance was 112.93 mm. The pelvis had risen 62.71 mm from launch and the center of mass 80.70 mm, against the 265.00 mm rung rise. The left hand, right hand and right foot remained anchored throughout the shift and traverse. Over the final 500 ms the four forces averaged **3.52, 8.45, 0.00 and 320.26 N**. The independent verifier checked all 41 servo targets and reproduced all 18,820 measured states and loads. [Traverse replay, native loads and contact timeline](left_foot_liftoff/traverse/native_replay.json)

In the earlier liftoff run the left foot remained airborne for the final 400 ms. The whole sole stayed at least 5 mm clear for the final 333 ms and ended 32.71 mm from rung 2. Both hands kept all five digit contacts. The right foot stayed loaded on rung 3. Maximum slip for the left hand, right hand and planted foot was 6.59, 8.97 and 12.90 mm/s respectively. In a continuation that held the last command, the right thumb lost opposition at 18.246 s while the wrist still carried +22.24 N. The left shoulder contacted rung 6 at 18.273 s. [Millisecond timeline](left_foot_liftoff/native_timeline.npz) · [Exact actuator targets](left_foot_liftoff/commands.npz) · [Constant-command continuation](left_foot_liftoff/endpoint_hold.json)

The forces are signed upward reactions from the named rungs. The sustained-unloading run kept the left foot below its 57.74 N threshold for 1.460 s. Both thumbs retained opposition and each of the other eight fingers carried load. The four-limb upper-stance measurement came from a separate run initialized with both feet on rung 3. Its left hand temporarily lost its grip during the first right-hand transfer. [Unloading video](mixed_stance/unloading/sustained/native.mp4) · [Unloading measurements](mixed_stance/unloading/sustained/native_replay.json) · [Elevated-start video and measurements](upper_hand_diagnostic/README.md)

A second elevated-start trial verified the full last left-hand transfer after a sustained three-limb stance. The four destination supports lasted 4.311 s. The last two seconds averaged **7.49, 1.78, 210.86 and 114.22 N** (left hand, right hand, left foot and right foot). That run also had an earlier support violation during the right-hand release. [Last-hand measurements](upper_hand_diagnostic/last_hand_receipt.json)

A separate left-foot-first run traversed with at least 17.52 mm clearance and held rung 3 for its final 2.060 s. A crossed left-foot placement allowed the opposite right foot to unload as well. It reached 2.641 mm of clearance at the last complete command boundary, below the 5 mm traverse requirement. The next command brought the moving right knee into contact with the planted left foot at 12.437 s. [Left-foot-first commands and measurements](left_foot_transfer/README.md) · [Crossed-foot measurements and first collision](left_foot_transfer/crossed_opposite_release.json)

## Kinematic reference timeline

Rung numbers refer to the physical climbing face of the G6 ladder. Each interval begins at its preceding settled stance. The nonmoving wrists and soles stay anchored throughout the kinematic transfer. The replay runs at normal speed and labels the current phase, intended rung and signed grip request.

| Time (s) | Motion | Left hand at end | Right hand at end | Left foot at end | Right foot at end |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.00–0.50 | Measured launch and settle | 7 | 7 | 2 | 2 |
| 0.50–16.14 | Right foot shifts load, lifts, traverses, lands and reloads | 7 | 7 | 2 | 3 |
| 16.14–43.40 | Left foot repeats the transfer | 7 | 7 | 3 | 3 |
| 43.40–60.60 | Right fingers open, wrist retreats and traverses, fingers close and hold | 7 | 8 | 3 | 3 |
| 60.60–74.60 | Left hand repeats the transfer | 8 | 8 | 3 | 3 |
| 74.60–76.60 | Final scored hold | 8 | 8 | 3 | 3 |

At each upper grasp, the checker finds an opposing thumb below the tread and all four fingers above. It checks foot patches, fingertip geometry and contacts on the named rungs every millisecond. Each hand holds for at least 1.0 s after closing, against the required 0.5 s. The full phase boundaries and contact counts accompany the export. [Schedule and joint order](manifest.json) · [Independent contact timeline](kinematic_check.json)

## Displacement and limits

The target is the initial mean plus the measured rung displacement of **(+96.452, 0, +265.000) mm** in world XYZ. The last two seconds are scored against the 20 mm position and 5° orientation tolerances. XYZ errors below are final minus target.

| Quantity | Initial XYZ (m) | Final XYZ (m) | XYZ error (mm) | Norm (mm) |
| --- | --- | --- | --- | ---: |
| Pelvis | (−0.721606, +0.001270, 1.342291) | (−0.624567, +0.001229, 1.606148) | (+0.588, −0.041, −1.143) | 1.286 |
| Center of mass | (−0.615345, +0.000975, 1.294562) | (−0.518911, +0.000982, 1.558625) | (−0.018, +0.007, −0.938) | 0.938 |

The pelvis orientation error is 0.198°. Terminal root translation and hinge rates are zero. The largest terminal angular velocity is below 3 × 10⁻¹⁶ rad/s. Minimum traverse clearance is 14.998 mm at 8.310 s (right foot), against a required 5 mm. The largest anchor translation is 0.010 mm. Maximum intended contact penetration is 0.576 mm. The bounded reference stays inside the model’s native joint ranges. Peak servo-target rate is 0.9874 rad/s (limit 1), and peak hinge acceleration is 16.50 rad/s² or less (limit 20). [Full extrema and endpoint vectors](kinematic_check.json)

## Force feasibility and measured execution

The quasi-static audit uses native digit and sole patches, unilateral normals, an inscribed friction pyramid, articulated gravity, joint torque limits and the archived signed hand-force ranges. The commanded foot-load ramps end at the 0.05 N touch threshold before each lift. All 3,831 command samples admit a solution. The minimum actuator torque reserve is 18.53% at 26.80 s, at the left thumb CMC pitch joint. At 27.12 s the narrowest feasible horizontal displacement of the gravity line is ±29.86 mm in the fixed-patch test. Some solutions exhaust their friction margin. The largest horizontal hand reactions in these solutions are 19.69 N left and 32.11 N right. These are model predictions. [Per-phase limits and reactions](screen.json) · [Time-resolved patches and force solutions](support_trace.npz)

The native experiment executes the recorded seven-second grip preparation and steps the gravity-loaded, free-root model at 1 ms with 20 ms servo commands. The 2 s hold control retains all four supports. Signed vertical loads below are measured world forces on the robot in newtons. A negative hand force points down. A hand can still carry a net force after one digit loses contact.

| Sample | Left hand | Right hand | Left foot | Right foot |
| --- | ---: | ---: | ---: | ---: |
| Measured launch | +4.25 | +4.64 | +161.70 | +164.37 |
| Direct commands, left-hand grasp lost at 1.123 s | +3.25 | +5.04 | +159.69 | +166.14 |
| Feedback, right-hand grasp lost at 3.406 s | +10.94 | −3.72 | +333.12 | 0.00 |
| Alternate foot path, left thumb lost at 5.917 s | +12.01 | +6.66 | +303.90 | 0.00 |
| Verified right-foot transfer, final 2 s mean | +4.70 | +10.04 | +299.75 | +19.90 |
| Deeper right-foot placement, final 2 s mean | +6.87 | +10.06 | +308.41 | +8.99 |

In the original feedback run, the right foot first measured zero reaction at 3.333 s. At the first failed sample the right index lacked a loaded rung contact, the opposite hand retained its grasp, and the pelvis tracking error had reached a maximum of 21.04 mm. In the alternate run the right sole remained 31.1 mm below, and 186.8 mm short of, its destination in world X. At failure the left thumb measured 0 N while the four left fingers retained 2.81–3.43 N each. Both verified right-foot trials continued through destination loading. Their final two-second means describe the mixed stance on rungs 7, 7, 2 and 3. The integrated upper-stance forces have yet to be measured. [Hold control](hold_control.json) · [Direct commands](native_raw/physics.json) · [Feedback trace](native_feedback/physics.npz) · [Alternate trial](recovery_standoff/diagnostic.json)

## Reproduce

Run from the repository root in the `teleopit` environment. The published bundle includes the compiled MuJoCo 3.8.1 scene, the measured launch and the right-foot seed. The headless geometry, support and physics commands work with this checkout alone. The MP4 renderer also needs a working MuJoCo OpenGL backend and an imageio FFmpeg encoder.

```sh
# Generate the full reference and verify all 1 ms samples and three altered copies.
python -m scripts.g1_o6_ascent_reference outputs/g1_o6/ascent_repeat
python -m scripts.g1_o6_ascent_check outputs/g1_o6/ascent_repeat --sensitivities

# Recompute the force and torque audit for all 3,831 control samples.
python -m scripts.g1_o6_ascent_screen outputs/g1_o6/ascent_repeat

# Render the synchronized full-body, left-hand and right-hand views.
python -m scripts.view.view_one_rung_ascent outputs/g1_o6/ascent_repeat --fps 15 --output outputs/g1_o6/ascent_repeat/replay.mp4

# Replay the successful native right-foot transfer.
python -m scripts.g1_o6_verify_right_foot_transfer --out outputs/g1_o6/right_foot_transfer

# Reintegrate the longest continuous floating run and render its three camera views.
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/left_foot_liftoff/whole_body/commands.npz --out outputs/g1_o6/lf_liftoff
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/lf_liftoff --out outputs/g1_o6/lf_liftoff
python -m scripts.view.view_native_ascent outputs/g1_o6/lf_liftoff --verification outputs/g1_o6/lf_liftoff/verification.json --out outputs/g1_o6/lf_liftoff/native.mp4 --wide-clearance

# Repeat the standing control, direct servo replay and original feedback trial.
python -m scripts.g1_o6_ascent_physics --baseline-hold --out outputs/g1_o6/ascent_hold
python -m scripts.g1_o6_ascent_physics --trajectory docs/g1_o6/one_rung_ascent/trajectory.npz --out outputs/g1_o6/ascent_raw
python -m scripts.g1_o6_ascent_physics --trajectory docs/g1_o6/one_rung_ascent/trajectory.npz --feedback --out outputs/g1_o6/ascent_feedback

# Reproduce the alternate measured foot-transfer failure.
python -m scripts.g1_o6_ascent_physics --trajectory docs/g1_o6/one_rung_ascent/recovery_standoff/probe.npz --out outputs/g1_o6/ascent_recovery
```

The original full-ascent physics trials exit with status 1 at their recorded first violation and save both JSON and NPZ results. To check the published trajectory directly, pass `docs/g1_o6/one_rung_ascent` to the checker. To regenerate the starting foot path separately, run `python -m scripts.g1_o6_ascent_foot_seed --out outputs/g1_o6/ascent_seed.npz`. [Implementation and experiment log](WORK_LOG.md)

## Artifact layout

- [trajectory.npz](trajectory.npz) contains 3,831 timestamps, 58 position coordinates, 57 tangent velocities and 41 servo targets. The free root uses world XYZ and a WXYZ quaternion. The 51 hinge coordinates include the passive O6 joints. The first `qpos`, `qvel` and `ctrl` equal the measured launch. Signed grip requests are left/right, with −1 open, +1 close and 0 hold. Planned support uses left hand, right hand, left foot, right foot, with 0 for a transferring limb.
- [manifest.json](manifest.json) records joint and actuator ordering, sites, rung assignments, model identity, source identities, phase schedule and thresholds. [scene.mjb.gz](scene.mjb.gz), [launch.npz](launch.npz) and [right-foot seed](seeds/right_foot.npz) are the replay and generation inputs.
- [kinematic_check.json](kinematic_check.json) records independently assessed geometry and sensitivity tests. [order_screen.json](order_screen.json) records the first invalid intervals, active contacts and reach errors for six rejected prefixes.
- [native_raw/physics.npz](native_raw/physics.npz) and [native_feedback/physics.npz](native_feedback/physics.npz) contain native measured contact identities, grasps, slip, all four reaction vectors, positions, velocities, servo targets, and tracking errors. [Replay receipt](replay_qa.json) records encoded frames and inspected contact phases.
