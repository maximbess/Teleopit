# Right-hand release from the raised stance

The left thumb stayed opposed on rung 7 as the right hand opened and lifted. Both feet had climbed from rung 2 to rung 3 in the same floating simulation. The controller shifted the body over the two feet, reduced the force and moment on the right wrist, and opened its six servos. At 26.639 s the projected center of mass was 8.39 mm inside the measured foot contact polygon. The right wrist carried a resultant force of 0.79 N. [Contact and balance measurements](balance_witness.json)

The independent replay confirmed right-foot landing at 10.125 s and left-foot landing at 22.786 s. The right hand unloaded at 25.940 s and lost source contact at 26.844 s. All six encoders and whole-hand clearance passed at 27.780 s. The first run held the left thumb and all four opposing fingers through 28.739 s, with both feet on 3, while the right wrist lifted toward 8. Its last sample carried **9.81 N left hand, 0.00 N right hand, 146.53 N left foot and 179.45 N right foot**. The verifier reproduced the recorded states and forces and measured zero external assistance throughout preparation and execution. [Watch the release and lift](lift.mp4) · [Verification](lift_verification.json) · [Issued commands](lift_commands.npz)

To regenerate all 1,437 issued commands, use single-threaded BLAS and the project Python environment. The capture comes from the full raised-stance route. The last row of the archive stores the terminal state.

```sh
python -m scripts.g1_o6_three_support_reach docs/g1_o6/one_rung_ascent/second_foot/routes/body/rise/commands.npz --mode fast --ticks 167 --out outputs/g1_o6/raised_reach/lift_issued.npz --check docs/g1_o6/one_rung_ascent/second_foot/grasp/raised_reach/lift_commands.npz
```

## Five-finger support during the approach

The original left middle finger progressively rolled off the front edge of rung 7. Adding finger flexion alone moved the first loss earlier. The next controller tracked a material point on each loaded left finger, using the arm, driven finger joints and their passive couplings to advance the contact points into the tread. With the left thumb and all four fingers still opposed, the open right hand reached rung 8. The right pinky made the first loaded contact at 29.686 s. The three anchors passed throughout all 31,400 native samples of this run in their assigned phases. The minimum whole-hand clearance during traverse was 7.279 mm. [Approach commands](approach_commands.npz) · [Measured upper-rung geometry](approach_geometry.json)

The closed-hand control used identical motor targets through 26.639 s. Both trials continued to 31.399 s. The table gives mean signed vertical forces during the final 500 ms of the open-hand approach, in newtons. Body weight was 334.336 N. [Four force traces](matched_loads.png) · [Window means for opening, retreat and traverse](matched_loads.json) · [Controls and native force vectors](matched_loads.npz)

| Support | Right hand open | Both hands kept closed | Change (N) | Change (percentage points of body weight) |
| --- | ---: | ---: | ---: | ---: |
| Left hand | 17.74 | 12.59 | +5.15 | +1.54 |
| Right hand | 0.00 | −0.64 | +0.64 | +0.19 |
| Left foot | 147.00 | 146.39 | +0.61 | +0.18 |
| Right foot | 169.22 | 176.02 | −6.80 | −2.03 |

```sh
python -m scripts.g1_o6_three_support_reach docs/g1_o6/one_rung_ascent/second_foot/routes/body/rise/commands.npz --mode pad --ticks 300 --out outputs/g1_o6/raised_reach/open_issued.npz --check docs/g1_o6/one_rung_ascent/second_foot/grasp/raised_reach/approach_commands.npz
python -m scripts.g1_o6_three_support_reach docs/g1_o6/one_rung_ascent/second_foot/routes/body/rise/commands.npz --mode pad-closed --ticks 300 --out outputs/g1_o6/raised_reach/closed_issued.npz --check docs/g1_o6/one_rung_ascent/second_foot/grasp/raised_reach/matched_loads.npz
```

## Right hand confirmed on rung 8

The right hand acquired opposition on 8 at 32.288 s. From 32.621 through 34.399 s, all five left fingers opposed on 7, all five right fingers opposed on 8, and both soles remained stable on 3. The 500th consecutive valid sample was 33.120 s. The independent replay matched every recorded position, velocity and vertical force across 34,400 samples. The floating robot received zero external assistance throughout. [Watch the transfer from the lower launch](right.mp4) · [Native verification](right_verification.json) · [Four support loads](right_loads.json) · [Motor commands](right_commands.npz)

| Measured interval | Left hand on 7 | Right hand on 8 | Left foot on 3 | Right foot on 3 |
| --- | ---: | ---: | ---: | ---: |
| 1.779 s mean, signed vertical reaction (N) | 13.29 | 8.10 | 144.67 | 168.21 |
| Final sample at 34.399 s (N) | 13.31 | 8.24 | 143.04 | 169.72 |

The ascent verifier reports the missing two-second terminal window because this run ends in the mixed hand stance. To replay from the lower launch and inspect the native verdict and loads, run these commands from the repository root.

```sh
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/second_foot/grasp/raised_reach/right_commands.npz --out outputs/g1_o6/right_upper
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/right_upper --out outputs/g1_o6/right_upper
python -m scripts.g1_o6_upper_reach_report outputs/g1_o6/right_upper
```

The acquisition controller tracks an upper wrist and finger reference while enforcing the left grasp and both measured foot contacts. After 33.100 s it maintains opposition on both hands. The complete input sequence can also be regenerated in single-threaded BLAS.

```sh
python -m scripts.g1_o6_three_support_acquire docs/g1_o6/one_rung_ascent/second_foot/routes/body/rise/commands.npz docs/g1_o6/one_rung_ascent/second_foot/grasp/raised_reach/upper_wrist_reference.npz --ticks 450 --grasp-only-from 33.100 --out outputs/g1_o6/right_upper/issued.npz --check docs/g1_o6/one_rung_ascent/second_foot/grasp/raised_reach/right_commands.npz
```
