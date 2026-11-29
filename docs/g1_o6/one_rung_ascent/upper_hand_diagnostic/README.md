# Upper-feet hand-transfer diagnostic

This independent MuJoCo experiment begins with both feet on rung 3 and both hands on rung 7. The robot starts at the 6.00 s pose of the upper-foot reference, with zero joint velocity. The native stance servo gains come from the verified G6 preparation. The controller requests a right-hand transfer to rung 8 followed by a left-hand transfer. Both feet and both hands reached their destination supports and remained stable for the final 4.187 s. The first required-support violation during seed settling occurred at 0.021 s. The left hand lost its required source grip at 1.807 s during right-hand release. The native replay matched the recorded poses exactly and measured zero unintended loaded contacts.

The replay applies the recorded 41 position targets every 20 ms, integrates gravity and the floating robot every 1 ms, and measures signed contact forces, digit opposition, tangential slip, support stability, unintended contacts and external assistance. One integration runs through all 36 s, including earlier guard failures. The separate ascent replay begins at the measured launch with both feet on rung 2.

[Watch the 36-second native replay](replay.mp4). The synchronized whole-body and hand views identify the elevated seed, show signed support loads, and retain the earlier grasp-loss annotation through the final hold.

Run these commands from the repository root to regenerate the measurements and video.

```console
python -m scripts.g1_o6_upper_hand_diagnostic --out outputs/g1_o6/upper_hand_diagnostic
python -m scripts.view.view_upper_hand_diagnostic --measurements outputs/g1_o6/upper_hand_diagnostic/measurements.npz --out outputs/g1_o6/upper_hand_diagnostic/replay.mp4
```

The first command writes `receipt.json` and `measurements.npz`. The arrays use support order LH, RH, LF, RF. The second support axis is source/destination for each limb. Times bound half-open intervals, so the terminal two seconds contain 2,000 native measurements.

| Final two seconds, signed upward N | LH 8 | RH 8 | LF 3 | RF 3 |
| --- | ---: | ---: | ---: | ---: |
| Minimum | 5.682 | 1.217 | 123.106 | 160.566 |
| Mean | 6.169 | 3.218 | 152.462 | 172.482 |
| Maximum | 6.693 | 4.165 | 180.560 | 181.849 |
| Last sample | 6.066 | 3.682 | 153.325 | 174.903 |

`commands.npz` contains applied controls, the measured starting pose, 20 ms recorded poses, reference poses, twelve reference digit commands, phase labels and required support rungs. `UpperHandServos.command` accepts the live native state, a 58-coordinate reference pose, twelve reference digit targets, four support rung IDs, the phase, and the two preceding measured foot vertical reactions. It returns the next 41 position targets. The caller integrates the physical model and enforces transfer gates.

## Qualifying left-hand transfer from the elevated experiment

A second command stream retained the mixed stance `[LH7, RH8, LF3, RF3]` for all 500 native samples before left-hand release at 18.700 s. The left hand unloaded, opened and traversed to rung 8 with a minimum clearance of 12.775 mm. The right hand and both feet held their assigned supports during the transfer. The production runner confirmed the destination grip for at least 0.500 s, then entered the final hold at 32.700 s. Every one of the 17,300 native samples from release through the end of the run passed those transfer gates. The four destination supports remained stable from 31.689 s through 36.000 s. [Transfer receipt](last_hand_receipt.json)

The upper-feet seed precedes both hand requests. Its initial settling first broke an assigned contact at 0.023 s. During the earlier right-hand release, the anchored left hand first lost opposition at 3.839 s. Over the full 36 s the simulation recorded zero unintended loaded contacts and zero external assistance. Each joint target changed by at most 0.020 rad per 20 ms. All 41 targets held constant for the final 3.92 s.

| Final two seconds of this command stream, signed upward N | LH 8 | RH 8 | LF 3 | RF 3 |
| --- | ---: | ---: | ---: | ---: |
| Minimum | 7.249 | 1.228 | 208.847 | 113.460 |
| Mean | 7.486 | 1.776 | 210.857 | 114.217 |
| Maximum | 7.723 | 2.412 | 211.612 | 114.808 |
| Last sample | 7.249 | 2.412 | 208.996 | 114.006 |

Reproduce the alternate stream from the same independently elevated initial state with the shared phase schedule.

```console
python -m scripts.g1_o6_upper_hand_diagnostic --last-hand-commands docs/g1_o6/one_rung_ascent/upper_hand_diagnostic/last_hand_commands.npz --out outputs/g1_o6/upper_last_hand
```
