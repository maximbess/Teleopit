# Finger-limit experiments

The starting point was the previously published floating-pelvis ascent on `dex-hand-exp`. The two criteria for this experiment were a peak below 25 N for the left little finger, including friction, and zero overextension across the three right-thumb joints. Both criteria apply throughout the same ascent. [Starting trajectory and measurements](../hand_loads/README.md)

| Experiment | Measured result |
| --- | --- |
| Replay the previous ascent at 1 ms | The left little finger peaked at 41.08244 N during release at 33.790 s. The right thumb IP reached −3.00677° during the left-foot transfer at 18.123 s. |
| Delay left little-finger opening and change the left wrist target during approach | The original release peak fell to 20.59 N in a full trial. Its largest remaining little-finger impact occurred during regrasp at 38.743 s and measured 24.98766 N. Changing release alone had moved the largest impact to regrasp. |
| Change right wrist pitch during the first foot transfer and adjust the supporting arm | A continuous 17.280 s replay kept all three right-thumb axes inside their ranges. The left little finger peaked at 11.05920 N. The right foot cleared the ladder by at least 15.92 mm and established support on rung 3. |
| Examine the right-thumb load during the second foot transfer | In the previous ascent at 18.123 s the right CMC pitch motor supplied its maximum +0.350 N·m of closing torque. Contact contributed −1.714 N·m about that axis. This motivated changes to arm and leg targets to redistribute the load. |
| Change where the foot lands and how the thumb opposes the rung | The right foot's settled position differed laterally by about 12 mm between two candidate trajectories. A local change to the supporting arm kept the thumb in range through the previous worst instant. Preserving thumb contact, foot clearance and the opposite hand's grip remained sensitive to foot placement. |

## Reproduce the first foot transfer

The following archive starts at the same measured lower stance as the full ascent. It ends during preparation for the second foot transfer. Its recording has zero failed physical samples. The independent whole-ascent verifier correctly flags the missing terminal stance at 17.280 s. [Commands](lower_foot_commands.npz) · [Recording](lower_foot_recording.json) · [Verification](lower_foot_verification.json) · [Finger and wrist audit](lower_foot_audit.json)

```sh
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/finger_limits/lower_foot_commands.npz --out outputs/g1_o6/finger_limits_first_foot
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/finger_limits_first_foot --out outputs/g1_o6/finger_limits_first_foot
python -m scripts.g1_o6_ascent_hand_loads docs/g1_o6/one_rung_ascent/finger_limits/lower_foot_commands.npz outputs/g1_o6/finger_limits_first_foot --require-finger-limits
```
