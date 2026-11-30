# Left-foot swing corridors at 18.820 s

Both routes reach a distributed top-face patch on tread 3 in scratch IK. In the floating simulation, the supporting left index finger loses contact before either route crosses the leading edge. The second foot remains airborne.

| Measurement | Lift first, then advance | Lift and advance, then turn |
| --- | ---: | ---: |
| First left-index loss in native execution | 19.010 s | 19.006 s |
| Scratch geometry samples at 1 ms | 7,101 | 5,821 |
| Minimum whole-leg clearance during traverse | 11.794 mm | ≥11.596 mm |
| Minimum entire foot clearance during traverse | 11.794 mm | 11.794 mm |
| Minimum clearance to either rail, including descent | ≥13.193 mm | ≥13.193 mm |
| Minimum clearance to the planted right leg | 62.461 mm | 62.461 mm |
| Narrowest joint margin | 0.02150 rad at left ankle pitch | 0.02150 rad at left ankle pitch |
| Peak swing joint speed / finite-difference acceleration | 0.8975 rad/s / 4.442 rad/s² | 0.8985 rad/s / 4.442 rad/s² |
| Start of controlled final descent | 25.480 s | 24.200 s |
| First native top-face geometry contact in scratch IK | 25.811 s | 24.531 s |
| End of descent | 25.920 s | 24.640 s |

## Measured starting state

Uninterrupted preparation and the first 941 archived command intervals reproduce all 58 positions and 57 velocities at the splice exactly. Tread 3 has half extents (40, 270, 19.05) mm and its top is at world Z 814.05 mm. At 18.820 s, the left sole site is 157.735 mm below the top, with the foremost collision vertex 49.264 mm behind the leading edge. Its lateral extent is +82.305 to +177.793 mm. Independent telemetry at 19.559 s puts the sole site 91.922 mm below the top and 94.587 mm below the planted right sole. The foot is then 106.101 mm behind the leading edge and 114.740 mm from the nearest surface. [Measured positions, surface witnesses and source hashes](boundaries.json)

The first straight sagittal lift placed the thigh against tread 4. The lift-first route turns the knee toward the side of the ladder before the high lift and then advances. The combined route begins by lifting and advancing with little toe rotation and turns later. The closest traverse pair on the latter is left thigh mesh 058 and tread 4. On the lift-first route it is left foot mesh 016 and tread 3 just before descent. The checks cover every eligible moving-leg collision pair, including all twelve sole meshes, the opposite leg, both rails and tread edges. Positive gaps reported as lower bounds have a separating plane through the complete convex shapes. Both routes have zero unintended contact samples. [Lift-first audit](lift_first_geometry.json) · [Combined-route audit](lift_advance_geometry.json)

The terminal collision footprint overlaps the tread by 53.878 mm fore–aft. Its lateral span is +40.12 to +248.51 mm at 80° of yaw and 7° of pitch. Two top contacts span 37.743 mm with 1.338 mm maximum penetration. The lowest heel-half vertex stays 13.83 mm above the top. The sole/heel traces use front and rear halves of the collision mesh in the foot frame. Hands, pelvis and stance leg retain their attained positions during scratch IK, with zero anchor-site translation and rotation. The initial commanded scratch motion is nearly stationary, while the attained left hip pitch is already moving. Its entry velocity changes by 0.211–0.212 rad/s in the scratch pose sequence. Native comparisons retain the measured initial velocity and all free-root dynamics. [Lift-first geometry trace](lift_first_geometry.npz) · [Combined-route geometry trace](lift_advance_geometry.npz)

## Commands and replay

Each row of the route archive contains absolute post-preparation time in seconds, the 41 native servo targets, a scratch pose, the phase suffix and waypoint indices. Row zero starts the interval at 18.820 s. Append the rows after the first 941 baseline intervals. Only the six named left-leg motors receive route targets. Their command equals the IK joint position plus the preceding measured servo preload, clipped to the native joint limits. Other motors follow the archived commands through the 19.540 s interval and use the saved continuation target beginning at 19.560 s. The entire stream respects 0.020 rad per tick. [Lift first](lift_first.npz) · [Lift and advance](lift_advance.npz) · [Hashes](commands.json)

The lead's original native matrix used the early handoff files below. The refined paths increase the penultimate waypoint pitch from 7° to 9° to restore ankle margin. This waypoint comes several seconds after the first physical failure. The refined commands were also rolled out from the measured state. Their first failing native samples and last valid contact readings are recorded individually. The next matched physical comparison is a correction acting before the left-index divergence with a right-foot-slip gate. [Original lift-first input](e3_lift_first.npz) · [Original combined input](e3_lift_advance.npz) · [Refined lift-first native trial](lift_first_native.json) · [Refined combined native trial](lift_advance_native.json)

## Landing controller and reproduction

`ToeLanding(model, data, support_fz, side="left", destination=3)` uses the swing and stance actuators named by side. For a left landing it requests at least 40 mm of projected overlap when available and fits a 1 mm seat using the convex foot geometry above the compiled tread. Clipping each hull to the tread footprint handles a heel that hangs below and behind the leading edge. Both archived right-foot command splices reproduce their first five physical intervals within 1e-8 rad. The left regressions exercise two sole pitches, including an overhanging heel.

From the repository root, run the route generator, geometry audit and controller regressions.

~~~sh
python -m scripts.g1_o6_second_foot_routes --out outputs/g1_o6/second_foot_a/rebuild
python -m scripts.g1_o6_second_foot_route_check outputs/g1_o6/second_foot_a/rebuild
python -m pytest -q tests/test_g1_o6_ascent_toe_landing.py
~~~
