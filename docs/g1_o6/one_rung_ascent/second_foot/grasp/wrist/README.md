# Wrist follow-up on the frozen advance route

The left index lost tread 7 at 18.998 s in the frozen advance route with the balance and ring interventions. On the last valid sample it carried 2.082 N and moved away from the upper face at 1.894 mm/s. Its tangential speeds were −1.354 and +3.348 mm/s in world x and y. The thumb still carried 12.879 N on a face with outward normal (−0.586, 0, −0.810). All three anchors passed their slip checks. The diagnostic used the archived preparation and measured lower launch. At 18.560 s the replayed boundary position and velocity matched the published state exactly.

Two arm commands tested these measured directions. The first rotated the wrist about the thumb contact with its axis parallel to the cross product of the thumb-to-index vector and the inward index normal. The second translated the wrist along the inward index normal while keeping its displacement along the thumb normal at zero. The arm Jacobian at 18.860 s converted each wrist motion to seven left-arm targets. The offsets rose through six 20 ms ticks with a cubic ramp, subject to ±0.060 rad per joint, native joint limits and the 0.020 rad per-tick slew limit. All other 34 actuator targets matched the frozen route exactly.

| Wrist motion and prescribed index offset | First failed native sample | Lost digit | Last valid foot front short of tread 3 | Lowest sole point below top |
| --- | ---: | --- | ---: | ---: |
| Unchanged | 18.998 s | Index | 69.81 mm | 163.35 mm |
| Thumb pivot, −0.15 mm | 18.990 s | Index | 69.33 mm | 163.48 mm |
| Thumb pivot, +0.15 mm | 19.006 s | Index | 70.25 mm | 163.20 mm |
| Thumb pivot, +0.40 mm | 19.017 s | Index | 70.86 mm | 162.96 mm |
| Thumb pivot, +0.80 mm | 18.917 s | Ring | 63.30 mm | 163.93 mm |
| Translation, +0.40 mm | 18.998 s | Index | 69.79 mm | 163.35 mm |

The +0.40 mm pivot held the index for 19 ms longer. During the wrist intervention the measured left-foot front retreated from 55.92 to 70.86 mm short of the tread. The sole rose 0.37 mm over that interval. The right foot remained loaded, with 12.06 mm/s slip at the last valid sample. The trial ended at the next left-index loss, with no tread overlap or destination contact. Stronger positive pivots first unloaded the ring. Whole-hand translation at the five tested amplitudes lost the index between 18.975 and 18.999 s. No condition reached a further physical milestone.

The [complete 11-condition table and last-valid pad measurements](report.json) include the frozen matrix hash and each tested plateau. The [executed commands](wrist_commands.npz) run through the complete 20 ms interval containing the first failure. The [time-stamped additive offsets](wrist_delta.npz) and [native trace](wrist_trace.npz) preserve the wrist correction and foot extents. Each offset is a commanded projection at the model Jacobian. The native trace measures the actual resulting motion.

From the repository root, the bounded series and selected native run can be repeated with the frozen matrix and the measured launch.

```powershell
$wrist = "docs/g1_o6/one_rung_ascent/second_foot/grasp/wrist"
python "$wrist/replay.py" docs/g1_o6/one_rung_ascent/second_foot/matrix/commands.npz
python -m scripts.g1_o6_ascent_native_record "$wrist/wrist_commands.npz" --out outputs/g1_o6/second_foot_c/wrist/native
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/second_foot_c/wrist/native --out outputs/g1_o6/second_foot_c/wrist/native
```

The independent native verifier returned **FAIL** at 19.017 s with the left index missing, 11.15 N on the left thumb and 4.44 mm/s left-hand slip. All 19,020 positions, velocities and vertical reactions reproduced exactly. All 26,020 assistance checks and all actuator slew checks passed. [Native verification](verification.json) · [Recording hashes](recording.json)
