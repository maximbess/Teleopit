# Reduced hand and wrist loads during one rung of ascent

The freely floating G1 reached rung 8 with both O6 hands and rung 3 with both feet. All four transfers and the two-second terminal stance passed. The independent replay matched every position, velocity and vertical reaction over 59,520 native steps. Extrinsic forces and floating-root actuation were zero throughout the ascent and the seven-second preparation. [Watch the replay](ascent.mp4) · [Native verification](ascent_verification.json) · [Issued actuator targets](ascent_commands.npz)

The revised commands reduce wrist effort during the foot transfer, open the six measured right finger axes before retreat, and hold the new right grasp for another 60 ms before the left hand moves. During the left-foot transfer, coordinated left wrist roll and little-finger extension reduced the normal force on that finger. The left little finger also follows a revised path around first touch on rung 8. All 41 position targets stayed constant for the final 2.82 s, from 56.700 through 59.520 s. The pelvis and every limb remained free to move under gravity and contact. Over the final two seconds, pelvic rotation relative to launch reached 4.93° against the 5° acceptance limit. The comparison below uses the original published 58.040 s ascent as its baseline. [Experiment log](EXPERIMENT_LOG.md)

## Final vertical reactions

Values are reactions on the robot, positive upward. The revised mean covers [57.520, 59.520) s. The published baseline starts at the same measured lower stance and ends on the same four rungs. Modeled robot weight is 334.34 N. [Four-support windows and phase-matched changes](support_loads.json)

| Support | Published mean (N) | Revised mean (N) | Change (N) | Change (pp of body weight) | Last native sample (N) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left hand | 5.53 | 4.14 | -1.39 | -0.42 | 4.03 |
| Right hand | -0.01 | 0.96 | +0.97 | +0.29 | 1.22 |
| Left foot | 121.66 | 118.46 | -3.20 | -0.96 | 119.10 |
| Right foot | 207.12 | 210.78 | +3.66 | +1.09 | 209.98 |

![Vertical reaction from each hand and foot over both ascents](support_loads.png)

### Vertical reactions through each hand transfer

| Hand event and interval | Left hand (N) | Right hand (N) | Left foot (N) | Right foot (N) |
| --- | ---: | ---: | ---: | ---: |
| Right hand, 200 ms before opening | 6.00 | -0.69 | 146.80 | 182.68 |
| Right hand, during retreat | 11.43 | 0.00 | 145.76 | 178.39 |
| Right hand, while clear | 10.84 | 0.00 | 145.52 | 177.52 |
| Right hand, 200 ms after confirmed regrasp | 13.26 | 8.68 | 146.19 | 166.15 |
| Left hand, 200 ms before opening | 13.11 | 8.93 | 146.31 | 165.85 |
| Left hand, during retreat | 0.00 | 11.41 | 146.81 | 176.28 |
| Left hand, while clear | 0.00 | 12.31 | 146.15 | 176.29 |
| Left hand, 200 ms after confirmed regrasp | 8.48 | 6.33 | 136.83 | 182.59 |

## Loads at the fingers and wrists

The wrist force and moment are magnitudes from the force/torque sensor at each hand mount. The digit reaction is the magnitude of the vector sum of rung forces on finger links, including friction. Summing digit contact normals measures opposing grip forces even when their net external reaction is small. Each peak below uses the full 1 ms stream. The load audit and the independent ascent verifier agree on all ten digit normal forces to within 1.8e-15 N over the entire run. [Revised audit](hand_load_audit.json) · [Baseline audit](baseline_hand_load_audit.json) · [Independent baseline crosscheck](baseline_crosscheck.json)

| Measurement | Left published | Left revised | Right published | Right revised |
| --- | ---: | ---: | ---: | ---: |
| Peak full hand–rung reaction (N) | 79.85 | 47.13 | 103.39 | 78.87 |
| Peak wrist force (N) | 54.52 | 23.95 | 72.82 | 47.06 |
| Peak wrist moment (N·m) | 4.06 | 3.15 | 5.81 | 5.60 |
| Peak net digit reaction (N) | 79.85 | 47.13 | 103.39 | 78.87 |
| Peak sum of digit normals (N) | 77.34 | 64.74 | 107.33 | 97.67 |
| Terminal mean wrist force (N) | 2.28 | 1.52 | 9.59 | 7.31 |
| Terminal mean wrist moment (N·m) | 0.46 | 0.44 | 1.15 | 1.01 |
| Terminal mean sum of digit normals (N) | 10.01 | 8.32 | 47.73 | 38.43 |

![Native peak envelopes of wrist and hand loads](hand_wrist_peaks.png)

### Digit force limits

Linkerbot lists 20 N for the thumb tip, 25 N for the other fingertips and 70 N for a five-finger grasp. The simulation resolves distributed contacts across distal, proximal and metacarpal links. The table shows peak force on the entire distal link. These values screen for potential loading beyond the published fingertip figures. Structural allowances for proximal impacts, adapter bending and a dynamic whole-hand load envelope remain unverified. [Linkerbot O6 specifications](https://www.linkerhand.com/details/LinkerHandO6/)

| Digit | Tip specification (N) | Left distal normal (N) | Left distal resultant (N) | Right distal normal (N) | Right distal resultant (N) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thumb | 20 | 6.78 | 13.96 | 8.78 | 14.79 |
| Index | 25 | 12.82 | 26.33 | 13.62 | 27.29 |
| Middle | 25 | 11.76 | 11.79 | 20.72 | 26.01 |
| Ring | 25 | 17.29 | 28.27 | 18.17 | 23.03 |
| Little | 25 | 22.75 | 41.08 | 17.85 | 20.65 |

All ten distal-link normal forces stayed below the corresponding published fingertip figures. The largest distal resultant, including friction, was 41.08 N at the left little finger. The left little finger reached 22.75 N normal force at 18.099 s. Contact in that sample was 8.8 mm from the modeled tip. The right little finger reached a 78.87 N resultant on the proximal link at 29.691 s. A hardware load rating for that contact location remains unverified.

## Rotation and actuator checks

All six modeled wrist axes stayed inside their rotation ranges. The native actuator limits are 25 N·m for roll and 5 N·m for pitch and yaw. Linkerbot lists nominal thumb bending speed of 0.66 rad/s. The archived simulation can request 1.00 rad/s thumb flexion. A separate 0.66 rad/s target-rate experiment first lost left middle-finger support at 9.153 s. Hardware duty cycle and thermal margins also remain unverified. [Unitree G1 model](https://github.com/unitreerobotics/unitree_mujoco/blob/main/unitree_robots/g1/g1_29dof.xml) · [O6 specifications](https://www.linkerhand.com/details/LinkerHandO6/)

| Wrist axis | Range (°) | Measured min to max (°) | Smallest margin (°) | Peak drive (N·m) | Time at limit (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left roll | -113.0 to 113.0 | -86.19 to -18.91 | 26.81 | 1.276 | 0.000 |
| Left pitch | -92.5 to 92.5 | -50.99 to 1.76 | 41.51 | 1.152 | 0.000 |
| Left yaw | -92.5 to 92.5 | -81.40 to 13.11 | 11.10 | 2.363 | 0.000 |
| Right roll | -113.0 to 113.0 | -9.82 to 52.85 | 60.15 | 3.911 | 0.000 |
| Right pitch | -92.5 to 92.5 | -90.07 to -13.53 | 2.43 | 4.459 | 0.000 |
| Right yaw | -92.5 to 92.5 | 26.15 to 80.85 | 11.65 | 4.968 | 0.000 |

The thumb flexion motors reached the model's 0.35 N·m cap for 49.101 s on the left and 51.649 s on the right. Saturation time counts native samples at either torque limit. The hardware continuous-duty rating remains unknown.

The largest active four-finger flexion was 87.24° at `left_o6_lh_pinky_mcp_pitch`. The compiled MCP limit is 91.67°. Linkerbot lists 92.59° of bending for the four fingers. [O6 hand specifications](https://www.linkerhand.com/details/LinkerHandO6/)

The compliant O6 joint stops permit measured overtravel under contact. Left little-finger MCP/DIP overextension changed from 4.91° / 4.31° to 0.000° / 0.000°. The largest remaining O6 excursion was 3.01° at `right_o6_rh_thumb_ip`. The passive thumb IP joints spent 19.977 s on the left and 39.507 s on the right outside their modeled travel. The corresponding flexion drives were already issuing their full +0.35 N·m closing torque at each thumb’s worst overextension. They were at that closing limit for 75.2% of the left and 93.1% of the right overextension samples. Individual angle extrema, times, drive saturation and the model's provisional ±0.35 N·m O6 drive limits are in the [joint and drive audit](hand_load_audit.json).

## Replay from the repository root

```sh
python -m scripts.view.view_one_rung_ascent docs/g1_o6/one_rung_ascent/hand_loads --viser
```

```sh
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/hand_loads/ascent_commands.npz --out outputs/g1_o6/hand_load_ascent
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/hand_load_ascent --out outputs/g1_o6/hand_load_ascent
python -m scripts.g1_o6_ascent_hand_loads docs/g1_o6/one_rung_ascent/hand_loads/ascent_commands.npz outputs/g1_o6/hand_load_ascent --trace
```

The MP4 includes the whole robot and both hands. The video receipt links the encoded frames to the recorded physics and the independent verdict. [Video receipt](ascent_video.json)
