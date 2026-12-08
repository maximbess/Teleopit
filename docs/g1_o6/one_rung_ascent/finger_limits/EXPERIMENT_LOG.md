# Finger-limit experiments

The starting point was the previously published floating-pelvis ascent on `dex-hand-exp`. The two criteria for this experiment were a peak below 25 N for the left little finger, including friction, and zero overextension across the three right-thumb joints. Both criteria apply throughout the same ascent. [Starting trajectory and measurements](../hand_loads/README.md)

| Experiment | Measured result |
| --- | --- |
| Replay the previous ascent at 1 ms | The left little finger peaked at 41.08244 N during release at 33.790 s. The right thumb IP reached −3.00677° during the left-foot transfer at 18.123 s. |
| Delay left little-finger opening and change the left wrist target during approach | The original release peak fell to 20.59 N in a full trial. Its largest remaining little-finger impact occurred during regrasp at 38.743 s and measured 24.98766 N. Changing release alone had moved the largest impact to regrasp. |
| Change right wrist pitch during the first foot transfer and adjust the supporting arm | A continuous 17.280 s replay kept all three right-thumb axes inside their ranges. The left little finger peaked at 11.05920 N. The right foot cleared the ladder by at least 15.92 mm and established support on rung 3. |
| Examine the right-thumb load during the second foot transfer | In the previous ascent at 18.123 s the right CMC pitch motor supplied its maximum +0.350 N·m of closing torque. Contact contributed −1.714 N·m about that axis. This motivated changes to arm and leg targets to redistribute the load. |
| Change where the foot lands and how the thumb opposes the rung | The right foot's settled position differed laterally by about 12 mm between two candidate trajectories. A local change to the supporting arm kept the thumb in range through the previous worst instant. Preserving thumb contact, foot clearance and the opposite hand's grip remained sensitive to foot placement. |
| Check that the right hand has opened before retreat | A candidate with a lower little-finger force failed the right-hand opening check at 27.780 s. Its largest measured opening coordinate was 0.10672 rad against the 0.10000 rad ceiling. Holding the wrist target for one more 20 ms command while the fingers continued to open brought the coordinate to 0.08672 rad at retreat. |
| Replay the extra opening interval through the final stance | The resulting 59.540 s run reached both upper rungs. The left little finger peaked at 24.20534 N at 38.793 s. An independent sum over all external contact surfaces reproduced the peak, including friction. The right thumb IP still crossed its lower bound by 2.28276° at 18.117 s. |
| Change the supporting arm during the left-foot transfer, then open the right digits earlier | The right thumb stayed in range through the old worst instant at 18.123 s. Its largest remaining excursion was 2.05258° at 18.911 s. Lowering the five right finger flexion targets by 0.018 rad starting at 26.540 s allowed the largest measured right finger opening coordinate to reach 0.09237 rad before retreat at 27.780 s. All four transfers passed on the 59.520 s schedule. |
| Retune the right arm after both regrasp events | The final published trajectory uses a coordinated right-arm adjustment from 40.440 s, with a partial return toward the original targets from 54.300 to 56.700 s. This reduced the cumulative IP overextension from 35.764 to 25.883 s on otherwise identical lower transfers. The full left little-finger peak was 24.53632 N, the right thumb yaw stayed in range, and final pelvic rotation stayed within 3.246° of launch. [Full results](README.md) |
| Carry a thumb-safe lower stance through right-hand opening | In a separate attempt, right-hand vertical force had already reached 1.07 N while its horizontal reaction still measured +12.26 N and −18.55 N. With the hand fully unloaded later in that run, the left thumb lost contact within 4 ms while the other four left digits remained loaded. The complete replay and the verified lower-only trajectory are supplied separately so their measurements can be reproduced. |

## Reproduce both foot transfers with the right thumb in range

This separate trajectory starts at the same measured lower stance and ends at 23.000 s with both feet supporting the robot on rung 3 and both hands on rung 7. The right-foot target moved 8 mm laterally. During the second transfer, an adjustment to left-knee flexion reduced departure load to 56.75960 N against a 56.93995 N ceiling, and the controller used measured foot position to guide the landing.

The right and left feet cleared the ladder by at least 15.6204 mm and 10.9467 mm respectively. The left foot first loaded rung 3 at 22.333 s and confirmed support at 22.845 s. All three stationary anchors persisted during each transfer. Across 23,000 native steps, the right thumb kept at least 0.11475° of margin across all three joints and the left little finger peaked at 21.78621 N. Independent verification found zero assistance and exact agreement in position, velocity and vertical reaction. The whole-ascent verifier first flags the missing terminal stance at the end of this partial trajectory. [Commands](lower_foot_commands.npz) · [Recording](lower_foot_recording.json) · [Verification](lower_foot_verification.json) · [Finger and wrist audit](lower_foot_audit.json)

```sh
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/finger_limits/lower_foot_commands.npz --out outputs/g1_o6/finger_limits_first_foot
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/finger_limits_first_foot --out outputs/g1_o6/finger_limits_first_foot
python -m scripts.g1_o6_ascent_hand_loads docs/g1_o6/one_rung_ascent/finger_limits/lower_foot_commands.npz outputs/g1_o6/finger_limits_first_foot --require-finger-limits
```

## Right-hand release with both finger limits satisfied

This separate trajectory uses the same floating launch. Both feet moved from rung 2 to rung 3, then the right hand unloaded and opened on rung 7. A change to the right little-finger opening target and anticipatory leg and arm targets kept the supporting left hand in opposition as the moving fingers cleared the ladder. The partial recording ends at 27.100 s. [Commands](right_release_commands.npz) · [Recording](right_release_recording.json) · [Independent physics verification](right_release_verification.json)

The right thumb remained within all three compiled ranges throughout. The left little finger peaked at 21.78621 N including friction. The independent replay matched position, velocity and all four vertical reactions exactly at the native sampling times. It measured zero external or floating-root assistance through the seven-second preparation and the motion. [Native finger and wrist audit](right_release_audit.json)

At 27.013 s, the right hand first met all three conditions together. All six encoders indicated opening, source contact was zero and every ladder surface was at least 5 mm away. From that sample through 27.099 s, the left hand and both feet remained planted for 87 consecutive 1 ms samples. Clearance ranged from 17.291 to 27.238 mm. It measured 27.228 mm at the final command boundary. [Contact and encoder measurements](right_release_geometry.json)

During the 80 ms of commanded retreat, the right wrist moved -34.98, +4.15, +11.55 mm in world X, Y, Z. The right hand had yet to reach rung 8 when this recording ended. Continued retreat repeatedly broke left-thumb opposition. The whole-ascent verifier flags the missing terminal stance.

Holding the final servo targets caused the left thumb's normal force to reach 0 N at 27.102 s. The four other left digits still carried load and both feet remained planted. The right hand remained clear with zero force on rung 7. [Continuation measurements](right_release_geometry.json)

```sh
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/finger_limits/right_release_commands.npz --out outputs/g1_o6/right_release
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/right_release --out outputs/g1_o6/right_release
python -m scripts.g1_o6_ascent_hand_loads docs/g1_o6/one_rung_ascent/finger_limits/right_release_commands.npz outputs/g1_o6/right_release --require-finger-limits
```

## Final retreat trial

The last controller trial reached 27.140 s. The right hand was open, with a maximum absolute encoder reading of 0.04581 rad. The wrist still needed to move +280 mm in world X, −185 mm in Y and +241 mm in Z to reach the selected rung-8 grasp. Every tested direct-traverse command failed the planted left-foot support check in its first 20 ms command interval. The right hand never established contact on rung 8 in this trial. [Last trial commands](last_retreat_trial.npz)

The 27.140 s archive contains the controller trial through retreat. Independent recording, contact verification and the finger audit cover the separately archived 27.100 s trajectory above. The reported four final loads and the published video come from the complete 59.520 s ascent. [Full-ascent measurements and replay](README.md)
