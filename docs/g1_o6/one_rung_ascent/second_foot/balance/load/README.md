# Reversible shift toward the newly landed left foot

After 2 s on the confirmed four-support stance, the robot moved its center of mass toward the left foot and transferred **19.37 N** to that foot for a 240 ms plateau. The matched hold carried 31.89 N on the left foot and the shifted stance carried 51.26 N. The left foot remained on the top of tread 3, its source stayed clear, the right foot remained on 3, and both hands retained loaded opposition on 7.

## Matched load and motion

Each change below is the shifted measurement minus the unshifted measurement at the same native millisecond. Positive vertical force is upward on the robot. The plateau spans 24.960 through 25.199 s. The requested left-foot increase is 20 N throughout. COM motion is horizontal displacement relative to the control, projected from the capture COM toward the left sole.

| Plateau measurement | Pressure and COM shift | Pressure only |
|---|---:|---:|
| Left hand, mean vertical force change | −0.236 N | −0.029 N |
| Right hand, mean vertical force change | +0.071 N | +0.054 N |
| Left foot, mean vertical force change | **+19.369 N** | **+19.696 N** |
| Right foot, mean vertical force change | −19.341 N | −19.731 N |
| Left-foot tracking error, RMS | 1.017 N | 0.310 N |
| Mean COM movement toward the left foot | +1.459 mm | −0.031 mm |

In the combined shift, the left-foot increase ranged from +18.27 to +21.08 N across the plateau. All command offsets had returned to zero by 25.480 s. From 25.480 through 25.619 s the combined trial averaged −0.093 N relative to the unshifted left foot, with 0.133 N RMS error. Mean projected COM displacement was −0.440 mm in that window and −0.294 mm at its end. The pressure-only trial averaged −0.125 N with 0.126 N RMS error in the same window.

![Signed left-foot load and center-of-mass motion relative to the unshifted hold](weight_shift.png)

## Experiment

The launch, right-foot transfer, left-foot touchdown and first 2 s after left-foot confirmation use the existing lower-launch hold. The left foot unloaded at 17.120 s, lost source contact at 17.731 s and cleared at 17.827 s. At 22.271 s, toe collision mesh 016 first loaded the top of tread 3. Its initial normal had world Z component 0.986 and its tangential speed was 343 mm/s. The foot settled below the slip limit at 22.287 s. The 500th stable sample at 22.786 s carried 32.04 N. The variants share all commands through 24.800 s, including the first zero-offset interval. Both have the same integrated positions and velocities as the hold at 24.800 s. The first changed command was issued at 24.820 s. [Unshifted hold commands](../../hold/commands.npz)

At capture, the pressure controller uses the native normal loads to average each limb’s contact position and linear Jacobian. It solves for the smallest change in contact forces that conserves total force and moment while shifting vertical force from the right foot to the left. It converts the compensating joint torques to body-servo target offsets. The hands retain the hold’s finger commands. No calculated wrench is applied to the simulation. The left-foot request rises smoothly for 160 ms, holds for 240 ms, and returns to zero over 180 ms.

The combined controller adds a 2 mm horizontal COM displacement request along the measured bearing to the left foot. Inverse kinematics keeps the four site twists near zero. A 2 mm reverse pulse begins at 25.120 s, holds briefly and ends at 25.480 s to arrest the measured COM motion. All targets retain the 1 rad/s slew bound. Across the 820 ms comparison, the largest left-foot slip was 2.67 mm/s and the largest right-foot slip was 5.54 mm/s. Each native sample met the four-support gate. The experiment ends with both feet on 3 and both hands on 7.

## Independent verification

Both independent command-only replays measured 3.333 s of continuous stable left-foot destination contact, preserved all three anchors, passed the control slew and zero-assistance audits, and matched every recorded position, velocity and signed vertical force exactly. For each intervention, the 820-sample comparison also exactly matched the independent per-step forces, slip, digit loads, source contact, support stability and COM positions. Both full-ascent verdicts are FAIL at 25.620 s for the missing upper-hand terminal hold. The verified endpoint for this second-foot milestone is [7, 7, 3, 3].

## Replay

Run the following from the repository root in the project’s MuJoCo environment. The generator replays the lower-launch control stream, checks its capture state, generates the target offsets and checks every output array against the archived trial. Use a separate output directory for the raw independent record and verification.

~~~powershell
$case = 'docs/g1_o6/one_rung_ascent/second_foot/balance/load'
$hold = 'docs/g1_o6/one_rung_ascent/second_foot/hold/commands.npz'
$env:PYTHONPATH = (Get-Location).Path
python "$case/redistribute.py" $hold --move-com --out "$env:TEMP/weight_shift.npz" --check "$case/commands.npz"
python "$case/redistribute.py" $hold --out "$env:TEMP/pressure_shift.npz" --check "$case/pressure_commands.npz"
python -m scripts.g1_o6_ascent_native_record "$case/commands.npz" --out "$env:TEMP/weight_shift_record"
python -m scripts.g1_o6_ascent_native_verify "$env:TEMP/weight_shift_record" --out "$env:TEMP/weight_shift_record"
~~~

The compact trace contains all 820 native samples for each case. Arrays identify limb order, signed vertical forces, top-face and opposition stability, slip, source contact, unintended loaded contact, digit loads, and COM position and velocity. Full commands and independent receipts cover all 25.620 s from the lower launch. [Native traces](native.npz) · [Window statistics](comparison.json) · [Combined commands](commands.npz) · [Combined recording](recording.json) · [Combined verification](verification.json) · [Pressure-only commands](pressure_commands.npz) · [Pressure-only verification](pressure_verification.json)
