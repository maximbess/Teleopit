# Native left-foot elevation above tread 3

All collision vertices of the airborne left foot crossed the tread-top plane at 20.673 s and exceeded it by 5 mm at 20.701 s. At the final valid sample, 21.179 s, the lowermost toe vertex was 54.221 mm above the top and the lowermost heel vertex was 127.779 mm above it. The foot was still 183.281 mm behind the leading edge. The right foot remained loaded on tread 3, both hands retained loaded opposition on tread 7, and the left foot carried zero rung force. The next sample lost opposition at the right thumb. No loaded left-foot top-face contact occurred. [Last valid sample and earliest failure](independent.json) · [Native 1 ms approach trace](final_approach.npz)

## Intervention

The parent movement hit tread 4 with the left thigh at 20.385 s. A native distance witness 5 ms earlier locates mesh 058 at world (−510, +145, +1051) mm, opposite the tread’s front face and 125 mm from its +Y end. At that pose the derivatives of separation with respect to hip pitch, roll and yaw were +248, −82 and −7 mm/rad. A late pitch and roll adjustment moves the thigh away from the face. The narrow lateral lever arm explains the small effect of yaw. [Contact witnesses and Jacobians at eight attained poses](thigh_witness.txt)

The exact donor targets continue through 20.160 s. Over the next 0.32 s a smooth ramp adds (+0.140, −0.095, 0, +0.120, +0.020, 0) rad to left hip pitch, hip roll, hip yaw, knee, ankle pitch and ankle roll. The six target changes are bounded by the same joint ranges and 0.020 rad per tick. Past the donor’s final row, its measured command slope over four ticks decays exponentially with a 0.52 s time constant. Starting with that final row, the existing hand-contact preview seeks 0.6 N of reserve and carries 95% of its preceding hand adjustment into the next interval. The replay uses the free pelvis, original actuators and native contact surfaces.

The unchanged donor struck the thigh while the sole was 57 mm below top. The rearward correction alone raised the sole to 29.246 mm below top and switched the first failure to the left index finger at 20.514 s. With grip preview the sole continued upward for another 0.666 s. The fore–aft gap grew during this lift. [Matched native interventions](contrasts.json)

## Replay

The command archive retains the full 41-target stream from the lower launch, measured control-boundary positions and velocities, and the original phase/support labels. The final command window includes the failed sample so the independent verifier can observe the lost anchor. An independent native reintegration matched the instrumented approach exactly in positions, slip, signed forces, individual digit loads and edge gaps. [Commands](commands.npz) · [Independent replay comparison](independent.json)

~~~sh
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/second_foot/routes/high_sole/commands.npz --out outputs/g1_o6/second_foot_a/thigh/record
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/second_foot_a/thigh/record --out outputs/g1_o6/second_foot_a/thigh/verified
~~~

## Physical advance after elevation

Three further native trials start at the measured 20.800 s state on this route. The initial sole position is (−882.8, +147.0, +884.0) mm, with about 28° of toe-down pitch. Each trial adds left-leg IK joint offsets to the same attained controls while retaining rate limits and hand preview. The additional XYZ targets relative to this sole are (45, 0, 15), (90, 17, 25), and (150, 23, 27) mm. The three requested yaw changes are respectively 0°, +22°, and +48°. Each archive includes every applied control from lower launch. The native traces cover the common split through the first failing millisecond.

| Requested advance | Last valid time | Lowest vertex above top | Distance short of leading edge | First physical loss |
| --- | ---: | ---: | ---: | --- |
| 45 mm, yaw held | 21.299 s | +71.973 mm | 164.876 mm | Right thumb at 21.300 s |
| 90 mm with +22° yaw | 21.316 s | +66.497 mm | 157.567 mm | Left thigh mesh 057 against tread 4 at 21.317 s |
| 150 mm with +48° yaw | 21.439 s | +61.737 mm | 168.787 mm | Right thumb at 21.440 s |

The largest horizontal recovery was 25.714 mm relative to the previous last valid sample. The foot still requires 157.567 mm of additional advance to overlap the front edge. [45 mm targets](advance/fore_commands.npz) · [45 mm native trace](advance/fore_native.npz) · [90 mm targets](advance/turn_commands.npz) · [90 mm native trace](advance/turn_native.npz) · [150 mm targets](advance/turn_long_commands.npz) · [150 mm native trace](advance/turn_long_native.npz)

The full-ascent verifier reintegrated all 21,200 physics samples with zero disagreement in position, velocity and signed vertical load. All 28,200 assistance checks, including preparation, passed. All 43,460 ascent motor-target transitions satisfied the slew limit. The official verdict is **FAIL** at 21.180 s on right-hand thumb opposition. The last confirmed support assignments are [7, 7, 2, 3]. [Verifier report](verification.json) · [Native contact measurements](native_measurements.npz) · [Assistance audit](assistance.npz)
