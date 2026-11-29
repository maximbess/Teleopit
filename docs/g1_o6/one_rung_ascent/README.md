# G1 one-rung ascent with O6 hands

The 76.60 s whole-body **kinematic reference passes**. The right foot and left foot advance from rung 2 to rung 3, then the right hand and left hand regrasp on rung 8. The terminal four-contact stance lasts 3.00 s. An independent checker reconstructs all 76,601 poses at 1 ms resolution. A static force solution exists at every 20 ms command. [Replay with both hand close-ups](replay.mp4) · [Kinematic check](kinematic_check.json) · [Static force audit](screen.json)

**Floating physics now completes the right-foot transfer.** Starting from the measured launch, the robot unloads the right foot from rung 2, clears the ladder and loads rung 3. Both O6 hands maintain thumb opposition and contact from all four fingers on rung 7. The left foot stays planted on rung 2. Independent command replay checks every 1 ms, including the seven-second preparation. The full ascent still requires both hands on rung 8 and both feet on rung 3 for two seconds. [Measured right-foot video](right_foot_transfer/native.mp4) · [Replay and controls](right_foot_transfer/README.md) · [Independent measurements](right_foot_transfer/native_replay.json)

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
