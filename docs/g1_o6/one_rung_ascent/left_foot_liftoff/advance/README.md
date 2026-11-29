# Left foot clears rung 2 after a confirmed right-foot landing

The continuous native replay starts with both hands on rung 7 and both feet on rung 2. The right foot confirms rung 3 at 10.125 s. The left foot then lifts while both hands and the right foot remain stable for every 1 ms sample of the 6.840 s left-foot transfer. At 19.439 s its sole site has risen 159.941 mm, or 60.4% of the 265 mm rung pitch. The foot is still airborne. [Watch the measured replay](native.mp4) · [Read the independent measurements and source hashes](native_replay.json)

| At the final video frame, 19.439 s | Left hand | Right hand | Left foot | Right foot |
| --- | ---: | ---: | ---: | ---: |
| Measured rung | 7 | 7 | Airborne | 3 |
| Signed vertical force (N) | +15.081 | +9.166 | 0.000 | +320.962 |
| Slip speed (mm/s) | 6.060 | 10.054 | 0.000 | 17.483 |

The left sole had continuously cleared all eligible surfaces by at least 5 mm for 1.613 s. The smallest gap during its 1.500 s traverse was 12.476 mm. At the final video frame, the nearest surface was rung 3 at 132.079 mm, and rung 2 was 158.342 mm away. The full ascent still requires the left-foot landing, both upper grasps, the body rise and a two-second terminal hold. [Synchronized forces, slip, contacts and sole geometry](native_timeline.npz)

The saved prefix contains 972 complete 20 ms commands and a final measured boundary pose and velocity at 19.440 s. The separate actuator vector in `continuation_ctrl` reproduces the next attempted command. After 11 further valid 1 ms samples, the left index finger lost its loaded contact at 19.451 s. The last valid sample in that probe reached 160.656 mm above launch. The other three left fingers and thumb still carried load when the index unloaded. [Commands, measured states and next actuator vector](commands.npz)

## Reproduction

Run from the repository root with project dependencies installed. The recorder begins with the archived seven-second preparation and integrates the original floating model. The verifier independently repeats the preparation and every applied command. Its exit status is 1 for this partial ascent. The sole full-ascent violation is `missing_two_second_terminal_window`. The renderer and timeline exporter use the resulting receipt.

```text
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/left_foot_liftoff/advance/commands.npz --out outputs/g1_o6/replay_left_advance
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/replay_left_advance --out outputs/g1_o6/replay_left_advance
python -m scripts.view.view_native_ascent outputs/g1_o6/replay_left_advance --verification outputs/g1_o6/replay_left_advance/verification.json --out outputs/g1_o6/replay_left_advance/native.mp4 --wide-clearance
python -m scripts.g1_o6_liftoff_timeline outputs/g1_o6/replay_left_advance --verification outputs/g1_o6/replay_left_advance/verification.json --video outputs/g1_o6/replay_left_advance/native.mp4 --out outputs/g1_o6/replay_left_advance/native_timeline.npz
```
