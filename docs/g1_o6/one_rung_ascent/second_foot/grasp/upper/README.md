# Right-hand release from the attained two-foot stance

All four supports survived from the lower launch to the 25.000 s branch on LH7, RH7, LF3 and RF3. The next 4.400 s of closed-hand control preserved this stance. The aligned upper-hand controller briefly cleared the right hand from rung 7, then lost left-thumb opposition at 26.322 s. The right hand never established opposition on rung 8, so the left hand remained assigned to rung 7. [Native recording](recording.json) · [Trial comparison](comparison.json)

An independent command-only replay matched all measured joint positions, velocities and signed vertical reactions exactly across 26,340 native samples. It confirmed the right-hand unload criterion at 25.744 s and first contact loss at 26.049 s. The first failing sample was frame 26,322. Motor slew passed and external assistance stayed zero across 33,340 preparation and ascent steps. The completed support assignment was `[7,7,3,3]`. [Independent native verification](verification.json)

The 1,250 issued targets before the branch and the attained 58-position and 57-velocity state matched the parent exactly. Signed upward loads at capture were 6.991, 8.693, 32.159 and 287.190 N in LH, RH, LF and RF order. Both wrist transforms, both sole transforms, their angular and linear velocities, all joint velocities, six right-hand encoders and 41 applied motor targets are in the [capture](capture.json).

| Control after 25.000 s | First event that broke an assigned support | LH (N) | RH (N) | LF (N) | RF (N) |
| --- | --- | ---: | ---: | ---: | ---: |
| [Closed four-support controller](hold_commands.npz) | All four held through 29.399 s | 7.224 | 13.421 | 32.355 | 281.280 |
| [Release with live stance feedback](live_release_commands.npz) | Left middle finger at 25.680 s | 10.663 | 0.000 | 32.331 | 285.407 |
| [Aligned upper-hand servo with left-grip feedback](upper_release_commands.npz) | Left thumb at 26.322 s | 18.616 | 0.000 | 125.562 | 196.330 |
| [Upper-hand servo with a closed posture](upper_hold_commands.npz) | Right index at 25.071 s | 7.453 | 6.888 | 93.199 | 222.960 |

The live stance controller issued the same 134 pre-branch targets as the archived controller starting at 22.320 s. At release, its left-grip feedback and foot regulation remained active, and the six right-hand motors followed the measured opening template over 1.65 s. The first RH source contact gap occurred at 25.463 s. At the 25.680 s left-middle failure, the closed four-support comparison carried 6.294, 8.679, 32.236 and 286.606 N. Neither sole exceeded the 20 mm/s slip limit.

The second controller reused `UpperHandServos` and the archived upper-hand posture sequence beginning at its first release sample. MuJoCo differentiated each archived posture from that sample and applied the displacement to the attained floating posture. `HandTransfer` anchored its digit targets to the attained grip and the measured rung-7 wrist transform. The three-second opening used a fifth-order interpolation. The left-grip feedback evaluated a 1.6 N ordered-pad reserve. The first right-hand source gap occurred at 26.049 s. The right hand recontacted the source, then recorded zero signed load throughout 26.244–26.322 s. Its largest absolute finger encoder still read 0.771 rad at the first left-thumb loss, above the 0.100 rad opening limit. The left thumb registered 0.000 N while index, middle, ring and little fingers retained 3.498, 2.539, 2.159 and 10.420 N. The corresponding four-support hold carried 6.899, 9.453, 32.112 and 286.117 N. The archived servo's own closed-posture comparison lost the right index while transferring load to the left foot. [Archived upper-hand diagnostic](../../../upper_hand_diagnostic/README.md)

![Right-hand source force, signed foot loads and left-hand digit forces](first_failure.png)

The dotted vertical line marks the first right-hand source gap. The dashed vertical line marks the first left-thumb loss. The horizontal dotted line in the lower panel marks 1 N. Each sample represents one native millisecond. [Plot data](observations.npz) · [Figure generator](plot.py)

Three left-wrist adjustments rotated the thumb around the centroid of the opposing finger patches. Requested displacements of +1.5 and +3.0 mm caused earlier index losses at 25.887 and 25.710 s. A −1.5 mm displacement caused a ring loss at 25.823 s. The zero-offset trial without grip feedback lost the thumb at 26.290 s. Full event times, signed loads and the closed trial at each matched time are in the [comparison](comparison.json).

## Raised pelvis comparison

A separate lower-launch trajectory had raised its pelvis 104.773 mm since 23.000 s when it reached the 24.900 s branch. Both feet held and the right hand still had ordered opposition, with a −5.035 N signed upward reaction. Replacing only the six right-hand motor commands with a measured 1.65 s opening ended right-hand opposition at 25.070 s. The first sample without right-hand contact occurred at 25.465 s. Left-middle opposition failed at 25.529 s. The four loads were 4.402, 0.000, 38.515 and 298.301 N. The matched closed trial held at that instant with 5.571, −8.052, 40.852 and 294.191 N, then lost the right index at 25.660 s. Right-hand opening and destination opposition remained unconfirmed. [Raised release](raised_release_commands.npz) · [Matched closed controls](raised_hold_commands.npz) · [Events and loads](raised_comparison.json)

## Forward pelvis comparison

The forward-shift diagnostic branched at 24.100 s. The center of mass had advanced 24.0 mm since 23.000 s and reached 72.3 mm of advance on the closed trajectory. Right-hand opening began during the shift, before the 2 s post-landing hold ended. The unchanged motion first made loaded contact between the right shoulder and torso at 25.056 s. [Closed forward trajectory](../../routes/body/slow_advance/commands.npz)

| Release control | First absence of right-hand contact on rung 7 | First gate | Closest right-hand geometry to rung 8 | LH / RH / LF / RF at the gate (N) |
| --- | ---: | --- | ---: | --- |
| Shoulder-clearance feedback | 24.536 s | Distal thumbs collided at 24.685 s | 186.78 mm | 2.579 / 0.000 / 27.749 / 307.967 |
| Added wrist-center tracking and thumb rotation | 24.534 s | Left ring lost opposition at 24.623 s | 190.85 mm | 1.759 / 0.000 / 31.528 / 311.139 |

Both branches used the same 1.15 s right-hand digit opening and the same 1,205 pre-branch motor targets. The second branch tracked the captured wrist center and used the measured gap and closing speed between the distal thumbs to request up to 0.14 rad of wrist rotation. The wrist still moved 33.9 mm laterally by the first gate. The thumbs remained at least 84.5 mm apart through that gate. The closed comparison held all four supports at 24.623 s, carrying 0.998, −4.515, 32.216 and 314.060 N. Neither release verified encoder opening, entered retreat or loaded rung 8. [Native events and geometry](forward_comparison.json) · [Exact branch samples](forward_branches.npz)

The archive contains both post-capture streams and their applied targets. `forward_stream.py release OUTPUT.npz` and `forward_stream.py wrist OUTPUT.npz` prepend the shared lower-launch prefix. Both reconstructed archives matched every recorded field exactly. [Stream reconstruction](forward_stream.py)

## Replay

Run from the repository root with the documented MuJoCo environment. The recorder continues through the end of the last 20 ms command interval. The verifier retains the first failing native sample.

```console
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/second_foot/grasp/upper/upper_release_commands.npz --out outputs/g1_o6/upper_hand_replay
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/upper_hand_replay --out outputs/g1_o6/upper_hand_replay
```

Each command archive contains the full lower-launch stream, including `time`, `phase`, `support`, `moving`, `grip`, `ctrl`, `qpos` and `qvel`. `observations.npz` contains `hold`, `live_release` and `upper_release` arrays. Columns 0, 1–4, 5–8 and 9–12 are native time, signed vertical forces, tangential slip speeds and source-hand/destination-foot stability. Columns 13 and 14 are right-hand destination stability and measured opening. Columns 15–19 and 20–24 are left- and right-hand normal force by digit in thumb, index, middle, ring and little order.
