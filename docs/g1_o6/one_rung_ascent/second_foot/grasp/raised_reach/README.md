# Right-hand release from the raised stance

The left thumb stayed opposed on rung 7 as the right hand opened and lifted. Both feet had climbed from rung 2 to rung 3 in the same floating simulation. The controller shifted the body over the two feet, reduced the force and moment on the right wrist, and opened its six servos. At 26.639 s the projected center of mass was 8.39 mm inside the measured foot contact polygon. The right wrist carried a resultant force of 0.79 N. [Contact and balance measurements](balance_witness.json)

The independent replay confirmed right-foot landing at 10.125 s and left-foot landing at 22.786 s. The right hand unloaded at 25.940 s and lost source contact at 26.844 s. All six encoders and whole-hand clearance passed at 27.780 s. The first run held the left thumb and all four opposing fingers through 28.739 s, with both feet on 3, while the right wrist lifted toward 8. Its last sample carried **9.81 N left hand, 0.00 N right hand, 146.53 N left foot and 179.45 N right foot**. The verifier reproduced the recorded states and forces and measured zero external assistance throughout preparation and execution. [Watch the release and lift](lift.mp4) · [Verification](lift_verification.json) · [Issued commands](lift_commands.npz)

To regenerate all 1,437 issued commands, use single-threaded BLAS and the project Python environment. The capture comes from the full raised-stance route. The last row of the archive stores the terminal state.

```sh
python -m scripts.g1_o6_three_support_reach docs/g1_o6/one_rung_ascent/second_foot/routes/body/rise/commands.npz --mode fast --ticks 167 --out outputs/g1_o6/raised_reach/lift_issued.npz --check docs/g1_o6/one_rung_ascent/second_foot/grasp/raised_reach/lift_commands.npz
```
