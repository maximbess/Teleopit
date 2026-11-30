# Three-support balance during the left-foot swing

A small roll correction beginning at 19.320 s reduced lateral center-of-mass (COM) velocity from 142.04 to 135.43 mm/s at the nominal failure time. The left ring finger still carried 3.82 N there and first lost contact at 19.573 s, seven native samples later than the unchanged control. At that failure the swing sole remained 92.44 mm below the right sole. All five experiments ended before left-foot touchdown. [Matched commands](late_delta.npz) · [Native failure measurements](first_failures.json)

| Roll intervention | First failed sample (s) | Digit lost | Right-foot slip at loss (mm/s) | Left / right hand upward reaction at loss (N) | Left sole below right at loss (mm) |
| --- | ---: | --- | ---: | ---: | ---: |
| Unchanged control | 19.566 | Left ring | 17.31 | 6.64 / 3.62 | 93.51 |
| Roll from 18.560 s | 19.026 | Left index | 12.30 | 12.11 / 6.43 | 134.85 |
| Roll from 19.320 s | 19.573 | Left ring | 16.69 | 7.45 / 3.54 | 92.44 |
| Sixfold roll from 19.320 s | 19.465 | Right thumb | 14.32 | 13.16 / 27.89 | 104.52 |
| Shift from 12.600 s, after the right-foot transfer | 17.954 | Left ring | 12.76 | 4.86 / 3.32 | 249.04 |

![Lateral center-of-mass speed and supporting left finger loads. Crosses mark each first invalid native sample.](comparison.png)

A separate experiment used contact equilibrium to brake the swing and held all three anchors for 2.250 s. The combined route then raised the left foot 49.69 mm from the post-brake state before the left ring lost contact. [Three-support hover and route attempts](hover/README.md)

## Where lateral momentum came from

The nominal COM reversed lateral direction at 18.575 s and moved away from the planted right sole. During the final acceleration, from 19.360 s up to 19.566 s, the right foot exerted +11.906 N·s of lateral impulse on the robot. The right hand supplied −7.802 N·s, the left hand −0.782 N·s and the airborne left foot zero. The resulting +3.322 N·s agrees with the 34.081 kg robot's change in lateral momentum of +3.323 N·s. The right sole site moved 0.46 mm laterally as its maximum loaded contact slip speed reached 17.44 mm/s, below the 20 mm/s guard. Stance-foot shear outweighed the lateral restraint supplied by the hands while the foot remained valid. [Unchanged native trace](control.npz)

The first correction ramped right hip roll, right ankle roll and waist roll from 18.560 to 18.960 s. At 19.026 s it lowered lateral COM speed from 54.09 to 51.63 mm/s. Left index normal force fell from 2.76 to 0 N, while left ring normal force rose from 8.99 to 10.06 N. Checking only the 20 ms command boundaries missed the index loss. The second correction began just before the final acceleration and preserved the earlier index margin. Both smooth ramps held their final offset through the continuation interval. Scaling the later roll by six unloaded the right thumb at 19.465 s. The right hand still carried +27.89 N upward at that instant. [First correction trace](correction.npz) · [Later correction trace](late.npz) · [Sixfold amplitude trace](strong.npz)

At left-foot lift onset the nominal COM was already 144.16 mm to the left of the right sole. An earlier two-second roll ramp beginning after the right-foot transfer reduced this offset to 140.63 mm. The left ring then unloaded at 17.954 s. Moving the body closer to the stance foot by this amount did not maintain both hand grasps. These trials do not establish an infeasible right-foot placement. [Earlier shift trace](early_shift.npz)

## Handoff and reproduction

The parent is the native body-corrected command stream from commit `e65749bc941c23b1d69f6154e821f20d4a12ff18`. Every run started from the same seven-second preparation and replayed the original model from the lower launch. Unchanged 20 ms positions and velocities matched the archive at every checked boundary. The final archived command timestamp is the 19.560 s boundary. The tests applied the saved continuation target from that boundary onward. [Parent archive](../../left_foot_liftoff/whole_body/commands.npz) · [Configuration and parent hash](config.json)

Each correction archive contains `time` in seconds from lower launch and `delta` with 41 columns in native actuator order. Add the selected offset to the common baseline and keep the last offset after 20.180 s. The three roll targets are the only channels changed. The applied target slew limit is 0.020 rad per tick. The 18.560 s arm used a 0.400 s cubic smoothstep to offsets [+0.0105593, −0.0125, +0.0059923] rad on right hip, right ankle and waist roll, respectively. The 19.320 s arm used a 0.240 s smoothstep to [+0.012, −0.006, −0.006] rad. The next matched test is to pair the later correction with the swing path and measure which support first loses validity. [18.560 s offsets](delta.npz) · [19.320 s offsets](late_delta.npz)

The trace archives sample each 1 ms integration step using the native recorder's pre-step clock. They include signed world reactions, contact slip, both hands' five digit normal loads and their loaded contact-normal reaction vectors in world axes, COM velocity, sole sites and all ten fingertip sites, requested and executed roll targets, actual roll torques and remaining torque margin. The moving-foot clearance field is capped at 30 mm for the traverse guard. Trace samples after first failure describe the continued diagnostic rollout. The first-failure records check three anchored supports, unintended loaded contacts and left-foot traverse contact/clearance. The lead's independent verifier determines transfer acceptance. Text-file SHA-256 values use LF line endings. [Evidence hashes](sha256.json)

From the repository root, reproduce all five traces in a fresh output folder with the project Python environment and the repository on `PYTHONPATH`.

```powershell
$env:PYTHONPATH = (Get-Location).Path
python docs/g1_o6/one_rung_ascent/second_foot/balance/replay.py --out outputs/g1_o6/second_foot_b/replay
```

## Experiment log

1. Reintegrated the archived command stream from preparation, matched all 979 saved positions and velocities exactly, and reproduced the 19.566 s ring loss under the continuation target.
2. Tested isolated ±0.012 rad roll offsets and used their measured COM velocity, slip and ring/middle force sensitivities to choose the 18.560 s bounded correction. The 1 ms rerun revealed the earlier left index failure.
3. Integrated lateral impulses separately for each support to identify the source of the late acceleration. Tested right hip and waist roll alone and together around this acceleration. Their isolated first failures occurred at 19.571 and 19.568 s, respectively.
4. Tested an earlier stance shift with the accepted right-foot transfer unchanged. Replayed all five reported variants from preparation and checked the first failing native samples, command slew and roll torque margins.
