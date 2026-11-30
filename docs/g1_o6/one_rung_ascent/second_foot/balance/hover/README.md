# Airborne left-foot hover from the lower launch

At 18.240 s the robot began braking the left leg. Both hands stayed on tread 7 and the right foot stayed loaded on tread 3 for the next **2.250 s**. During a continuous 0.700 s interval from 18.940 s, the left sole stayed below 4.70 mm/s and the COM below 6.05 mm/s. The largest planted-foot slip in that interval was 13.11 mm/s and the lowest of the ten finger loads was 0.948 N. Over the two seconds from 18.490 s, the left sole moved within a box 4.32 × 5.31 × 3.52 mm across. At 20.490 s right-foot slip reached 20.254 mm/s. Both hand grasps were still valid. [Native hover trace and controls](hold_native.npz) · [First failed samples](outcomes.json)

At the 19.440 s hover checkpoint, the left sole site was 202.15 mm below the right site. The nearest left-foot mesh was 146.92 mm from the target tread, the lowest sole vertex was 202.96 mm below its top, and the sole fell 27.89 mm short of fore–aft overlap. The available hover therefore started below the approach to landing. [Measured checkpoints](checkpoints.json)

![Native swing height, COM speed and right-foot slip for the held foot and both route attempts. Crosses mark the first failed sample.](native_comparison.png)

## Moving out of the hover

The three runs used identical controls through 18.740 s. Both route attempts transferred the first scratch waypoint into the measured floating pose, kept the hover feedback active, and added a smooth position-and-orientation trajectory to the swing servos. Neither cleared the front edge or touched tread 3. The last valid values describe each physical run up to its first failed native sample. [Lift-first and combined scratch routes](../../routes/README.md)

| Request after 18.740 s | First failure | Sole-site rise from 18.740 s | Lowest sole vertex below top at last valid sample | Distance short of fore–aft overlap |
| --- | --- | ---: | ---: | ---: |
| Hold | 20.490 s, right-foot slip | −1.67 mm | 204.41 mm | 27.17 mm |
| Lift first | 19.944 s, left ring loses contact | +30.66 mm | 185.07 mm | 135.79 mm |
| Lift and advance | 19.582 s, left ring loses contact | +49.69 mm | 158.21 mm | 48.99 mm |

A position-only request toward the first lift-first waypoint produced 17.72 mm of rise before the right pinky unloaded at 20.260 s. Applying the full six-joint path increased vertical progress and moved more of the support demand onto the left grasp. The combined route retained both hands and the right foot through 0.841 s of route execution. This establishes upward motion from the hover. The original, uninterrupted swing still achieved a higher foot position. [Lift-first execution](lift_first_native.npz) · [Combined execution](lift_advance_native.npz)

## Controller and controls

The simulations used the measured seven-second preparation, the original compiled G6 model and the first 912 archived commands. At capture, a static contact-force calculation matched the measured contact forces and joint torques subject to free-root gravity equilibrium, the native friction cones and torque limits, and at least 0.5 N of modeled normal load for every supporting digit. The body servo targets ramped to captured angle plus static torque divided by native gain over 0.180 s, while the finger servos retained their measured preload. Native grasp preview adjusted the hand commands every 20 ms. From 0.200 s onward a 100 ms simulation preview corrected the leg and waist targets from the measured COM, both feet and both wrist positions. Per-tick corrections were limited to 0.0025 rad and every executed command remained within the common 0.020 rad slew bound. [Controller implementation](../../../../../../scripts/g1_o6_second_foot_hover.py)

At the same 18.240 s capture, freezing all servo targets kept the anchors valid for 0.158 s. A ramp to static-equilibrium targets alone yielded 0.246 s, ending with left-index loss. Restoring the captured finger preload and adding grasp preview extended this to 0.885 s, but sole speed had risen to 75.20 mm/s and COM speed to 51.62 mm/s by first loss. The COM and sole feedback produced the reported 2.250 s interval. With capture moved to 18.600 s, the same regulated hold first lost the left thumb at 19.280 s. These comparisons locate the compatible braking state on this command stream.

The full command archive ends at the 20.480 s control boundary and saves the next interval separately as **continuation_ctrl**. The unchanged-code independent verifier reproduced all 20,480 positions, velocities and vertical reactions exactly, confirmed the right-foot transfer at 10.125 s, passed all 27,480 assistance checks and found every ascent and preparation motor transition within its slew limit. Its full-ascent verdict is **FAIL** at 20.480 s because the two-second terminal window is missing. The separate continuation lost right-foot slip margin at 20.490 s. [Full commands](commands.npz) · [Independent verification](verification.json)

Each frozen state contains native actuator names, measured positions and velocities, previous and next servo targets, measured preload and the full MuJoCo integration state. Restoring each state on the prepared model and replaying its next 20 ms reproduced the uninterrupted positions and velocities exactly. [18.740 s route branch](state_18740.npz) · [19.440 s low-speed hover](state_19440.npz) · [20.240 s two-second hover](state_20240.npz) · [20.480 s continuation](state_20480.npz)

## Reproduction

Run from the repository root in the project environment. On this Windows machine, the generator used single-threaded BLAS and four native MuJoCo preview workers. The saved commands support independent reintegration without running the controller. Text-file checksums use LF line endings. [Checksums](sha256.json)

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m scripts.g1_o6_second_foot_hover --out outputs/g1_o6/hover_regenerated.npz
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/second_foot/balance/hover/commands.npz --out outputs/g1_o6/hover_verified
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/hover_verified --out outputs/g1_o6/hover_verified
```

The two route trace archives also contain their executed 41-servo targets and absolute command clocks from 18.240 s. Prepend the first 912 parent rows to replay either run. The trace sample clock labels the beginning of each 1 ms native integration step. All attributed failures were checked at every native step. [Parent launch commands](../../../left_foot_liftoff/whole_body/commands.npz)
