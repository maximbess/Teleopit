# Left foot first

This alternate moves the left foot from rung 2 to rung 3. Both hands remain closed on rung 7 and the right foot stays on rung 2. The floating simulation starts at the recorded 7.00 s launch. It runs for 10.34 s and checks both grasps, anchored slip, assigned contacts, moving-foot clearance and destination load every millisecond.

The left foot traverses with at least 17.52 mm clearance and carries load continuously for the final 2.060 s. Its terminal vertical reaction is 19.88 N. The largest slip of any anchored support is 9.93 mm/s.

Reproduce the native recording from the repository root.

```console
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/left_foot_transfer/commands.npz --out outputs/g1_o6/left_foot_transfer
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/left_foot_transfer --out outputs/g1_o6/left_foot_transfer/check
```

The independent report records the completed left-foot transfer and the remaining full-ascent terminal criterion. The command archive contains the 20 ms actuator targets, measured poses and velocities, support assignments and a terminal boundary at 10.34 s.

## Crossed left-foot placement and right-foot release

[Crossed-placement commands](crossed_opposite_release.npz) bring the left sole across the centerline to about 25 mm on the robot’s right side. The left foot lands on rung 3 with both hands gripping rung 7. The right foot then unloads from rung 2. Its vertical reaction first reaches zero at 12.263 s. At the last native sample, the right foot has 2.641 mm of clearance and the left foot carries 319.21 N. The right-foot traverse and landing remain unfinished.

The archive ends at the 12.42 s control boundary and includes the measured floating-base poses and velocities. The [release receipt](crossed_opposite_release.json) summarizes the per-millisecond independent replay and supplies the next attempted control target. In that separate test the right foot reached 2.972 mm of clearance at 12.436 s. The right knee then touched the planted left foot at 12.437 s while both hands and the left foot still met their support criteria. Reproduce the published prefix with the standard recorder and verifier.

```console
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/left_foot_transfer/crossed_opposite_release.npz --out outputs/g1_o6/crossed_opposite_release
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/crossed_opposite_release --out outputs/g1_o6/crossed_opposite_release/check
```
