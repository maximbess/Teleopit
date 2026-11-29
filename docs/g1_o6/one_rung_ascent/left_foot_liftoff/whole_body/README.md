# Floating ascent through the second foot’s traverse

The right foot transfers from rung 2 to rung 3 with both hands gripping rung 7. The left foot then clears rung 2 and rises 170.68 mm from launch. At the last video frame it is 94.59 mm below the planted right sole. The pelvis has risen 67.10 mm and the center of mass 92.10 mm against a required 265 mm. The simulation starts from a single lower-stance reset and uses the 41 native servos and contact forces. [Watch the full measured run](native.mp4)

| Signed upward reaction on the robot | Left hand | Right hand | Left foot | Right foot |
| --- | ---: | ---: | ---: | ---: |
| Supporting rung at 19.559 s | 7 | 7 | Airborne | 3 |
| Last measured sample (N) | +9.382 | +3.755 | 0.000 | +348.872 |
| Mean over the last 0.500 s (N) | +14.338 | +6.907 | 0.000 | +319.754 |

The right foot confirmed its destination at 10.125 s. The left sole stayed contact-free for the final 1.800 s and cleared the ladder and other eligible surfaces by at least 5 mm for 1.733 s. Minimum clearance throughout its 1.620 s traverse was 12.476 mm. At the endpoint the nearest surface was rung 3, at 114.740 mm. Both hands retained thumb opposition and four loaded fingers throughout the traverse. [Synchronized native forces, slip, rung contacts and sole coordinates](native_timeline.npz)

The [command archive](commands.npz) contains the applied actuator targets and measured floating-base and joint coordinates. A fresh simulation reproduced all 19,560 states, velocities and signed vertical loads exactly. All 26,560 assistance checks passed, including the seven-second preparation. All motor commands passed the 1 rad/s rate limit. The full-ascent verdict is **FAIL** because the four-limb terminal hold was never reached. [Independent verification](verification.json) · [Endpoint, video checks and file hashes](native_replay.json)

The saved next command first loses left ring-finger contact at 19.566 s. At that time the left thumb still presses the rung with 16.72 N. The left foot is airborne and the right hand and right foot remain planted. [Next-command measurements](endpoint_hold.json)

## Reproduce the recording

Run from the repository root in the project environment. The verifier writes its report and returns status 1 for this incomplete ascent. The renderer uses the resulting report.

```sh
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/left_foot_liftoff/whole_body/commands.npz --out outputs/g1_o6/ascent_body_replay
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/ascent_body_replay --out outputs/g1_o6/ascent_body_replay
python -m scripts.view.view_native_ascent outputs/g1_o6/ascent_body_replay --verification outputs/g1_o6/ascent_body_replay/verification.json --out outputs/g1_o6/ascent_body_replay/native.mp4 --wide-clearance
python -m scripts.g1_o6_liftoff_timeline outputs/g1_o6/ascent_body_replay --verification outputs/g1_o6/ascent_body_replay/verification.json --video outputs/g1_o6/ascent_body_replay/native.mp4 --out outputs/g1_o6/ascent_body_replay/native_timeline.npz
```
