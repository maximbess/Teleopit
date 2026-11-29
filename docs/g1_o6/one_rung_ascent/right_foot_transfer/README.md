# Native right-foot transfer

The recorded G6 moves its right foot from rung 2 to rung 3 while both hands stay closed on rung 7 and the left foot stays on rung 2. The 10.00 s replay starts from the measured 7.00 s launch state and accepts all 10,000 native intervals. It holds the new support continuously for 2.177 s, with 18.21 N vertical right-foot reaction at the endpoint.

Run from the repository root with the teleopit Python environment.

```console
python -m scripts.g1_o6_verify_right_foot_transfer --out outputs/g1_o6/right_foot_transfer
```

The verifier reconstructs the archived launch and integrates the controls once, with the floating root and the original contact model. It writes the 1 ms pre-step states, commands and post-step contact measurements in `physics.npz`, along with `transfer.json`. The bundled `commands.npz` includes 20 ms commands, measured state at each control boundary, planned support assignments, and a terminal timestamp of 10.00 s. The final row marks the end of the last command interval.

Both hands stay on their measured contacts through a right-sided lateral shift. At 2.02 s the right foot begins to lift. It traverses from 4.02 s with at least 15.89 mm of whole-foot clearance. At 6.70 s `ToeLanding` captures the attained sole and wrist frames. It guides the toe forward over the tread and then down, using bounded joint targets, measured stance rotation and hand reactions. The descent begins at 7.36 s and the load phase at 7.84 s. The highest slip on any anchored contact is 8.28 mm/s.

The endpoint has supports on rungs 7, 7, 2 and 3 in left-hand, right-hand, left-foot and right-foot order. The full one-rung ascent additionally requires the left-foot transfer, both hand transfers, and the final two-second stance.

## Deeper placement

A second verified stream places the right sole site at world x = −0.578 m, about 12 mm behind the rung center and 96 mm forward of the first landing. The controller begins the final reach at 7.48 s, descends at 7.76 s, and enters the load phase at 8.24 s. Both hands and the stationary foot stay on their assigned rungs throughout the 10.26 s replay. The minimum traverse clearance is 17.64 mm and destination support persists for 2.029 s. The right foot remains lightly loaded, averaging about 9 N during the last two seconds.

```console
python -m scripts.g1_o6_verify_right_foot_transfer --commands docs/g1_o6/one_rung_ascent/right_foot_transfer/deep_commands.npz --out outputs/g1_o6/right_foot_transfer_deep
```
