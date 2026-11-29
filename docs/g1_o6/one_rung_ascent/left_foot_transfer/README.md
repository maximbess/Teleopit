# Left foot first

This alternate moves the left foot from rung 2 to rung 3. Both hands remain closed on rung 7 and the right foot stays on rung 2. The floating simulation starts at the recorded 7.00 s launch. It runs for 10.34 s and checks both grasps, anchored slip, assigned contacts, moving-foot clearance and destination load every millisecond.

The left foot traverses with at least 17.52 mm clearance and carries load continuously for the final 2.060 s. Its terminal vertical reaction is 19.88 N. The largest slip of any anchored support is 9.93 mm/s.

Reproduce the native recording from the repository root.

```console
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/left_foot_transfer/commands.npz --out outputs/g1_o6/left_foot_transfer
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/left_foot_transfer --out outputs/g1_o6/left_foot_transfer/check
```

The independent report records the completed left-foot transfer and the remaining full-ascent terminal criterion. The command archive contains the 20 ms actuator targets, measured poses and velocities, support assignments and a terminal boundary at 10.34 s.
