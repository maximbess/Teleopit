# Pose agent prompt

You are fixing and adding Unitree G1 ladder reset poses in this repo. Do the work yourself in MuJoCo. Do not ask a language model to invent joint deltas. Those guesses are measured from the seed, and a 0.5 s PD hold does not reach them, so the hands end up inside rungs or too far away to latch.

## What a good pose is

A pose is one reset in the middle of a climb. Hands are on 0-based rungs 7–10. Feet are on rungs 3–5. It is not the bottom start and not the top.

Every pose states three things, and the body must match all three after the hold:

- Arms uncrossed or arms crossed.
- Which hands are latched, and on which rung. A free hand is in the air between rungs.
- Which feet are planted, and on which rung. A lifted foot is in the air, about halfway to the next rung.

Uncrossed means the left grip is on the robot's left (negative y) and the right grip is on the robot's right (positive y). Crossed means those sides are swapped. Say so in the pose name. The default instructions assume uncrossed, which is why a crossed pose has to be built on purpose.

## Geometry that the numbers have to hit

World frame: +z up, +y robot left, climber on the negative-x face looking toward +x. The climb-face rails run from `(-1.05, ±0.35, 0)` to `(0, ±0.35, 2.80)`. There are 14 rungs, 0-based. The center of rung `k` is

```text
x = -1.05 * (1 - (k + 1) / 15)
z = 2.80 * (k + 1) / 15
```

Rungs are axis-aligned boxes, 0.11 m deep and 0.07 m tall, spanning `y = ±0.35`. They are not rotated onto the rail. One rung up is about `+0.070 m` in x and `+0.187 m` in z.

After the hold:

- A planted foot site (`left_foot`, `right_foot`) sits near `(rung_x, foot_y, rung_z + 0.043)`.
- A latched grip site (`left_grip_site`, `right_grip_site`) sits on the climber side of its rung, near `(rung_x - 0.08, ±0.18, rung_z)`. Keep `|y| < 0.30` so the hand clears the rail. The grip site is 0.10 m along the wrist yaw link, so the wrist itself is not the contact point.
- A free hand or a swing foot is about 0.07 m toward the climber (`-x`) and halfway up to the next rung. It is not inside a box.
- The head site is 0.43 m above the torso. The torso stays roughly parallel to the rail (seed pitch about `+0.082` rad about +y) unless the sentence says to lean.

The seed keyframe is feet on rung 3 and hands on rung 7: root `(-0.816186, 0, 1.576016)`, quat wxyz `(0.999150, 0, 0.041219, 0)`. Start a new pose from that settled pose, or from the nearest accepted JSON, and move one limb at a time. Write all 29 joint names explicitly. Do not write regex patterns into a pose file.

## Pass rule

Settle for 0.5 s with `LadderSim` (`timestep 0.005`, `attach_distance 0.14`, `penetration_m 0.01`). `report["ok"]` is true only when all of these hold:

- Joint commands are inside their ranges. The simulator clamps, but an unclamped command that exceeds the range fails.
- Root z stays at least 0.5 m and nothing touches the floor.
- No robot geom sinks more than 1 cm into a ladder geom. The written pose has to pass this before the hold, not only after the body is pushed out.
- Every latched hand is within 0.14 m of that rung's grip capsule. A free hand must have `latched` false and rung `-1`.

Then render both cameras and look at the images. They are 60° left and 60° right of the climb face, cropped to the ladder and the robot. Red sphere means latched, blue means free. Both views must show the sentence: the cross, the lifted limb, and the planted feet. A numeric pass with the wrong limb in the air is not done.

## How to fix a failed hold

Read `grab_range`, `penetrations`, `root_pos`, and `settled_joints`. Change the commanded pose by a few centimeters or a small joint step, then settle again. Do not paste the settled joints in as the next command and expect them to stay there. The hold sags.

- Latched hand farther than 0.14 m: move the root about `+0.03` m in x (toward the ladder), or reach with that arm (more negative shoulder pitch, then elbow). Check the grip site, not the wrist body.
- Hand or wrist inside a rung: move the root about `-0.03` m in x, and pitch the wrist so the grip sits on the climber side of the box.
- Thigh or knee inside the rung above a planted foot: move the pelvis `-x` and a little `+z`, and open that knee. The shin should hang behind the next box, as in the seed.
- Foot on the wrong rung: shift the root by about one rung (`+0.07` x and `+0.187` z per rung up from the seed feet on rung 3) and keep the stance knee nearly straight.
- Lifted foot still on a tread: flex that hip and knee until the foot site is between its stance rung and the next one, 0.07 m toward `-x`.
- Crossed arms still on their own sides: flip the shoulder rolls relative to the seed (seed left roll is positive, right roll is negative) and swap the grip y targets.
- Root fell or a joint hit its stop: back off that one change. Do not add a second compensation in the same step.

Stop when `ok` is true and both images match. If ten settles do not get there, the target rung is too far from the seed for one root shift. Split the height change across root z and the knees instead of stretching one arm.

## Where the files go

Accepted poses that training should sample live in `train_mimic/tasks/tracking/config/ladder_poses/`. Each file is the settled pose JSON: `name`, `latched` (two booleans, hands only), `rungs` (`left_hand`, `right_hand`, `left_foot`, `right_foot`, with `-1` in the air), `root_pos`, `root_rot` wxyz, and `joint_pos`. Training draws the seed keyframe and every JSON file in that directory uniformly. The seed stays the robot default. A new file is picked up on the next run. Name the file after the pose, long enough that two sentences cannot share a prefix.

The poses training already samples, and the sentences still missing, are listed in `train_mimic/tasks/tracking/config/ladder_poses/README.md`. Add or remove a row there in the same change as the file. One file per sentence.

## Commands

Use `/opt/anaconda3/envs/teleopit/bin/python`. Set `MPLCONFIGDIR` to `outputs/mpl`. From the repo root:

```bash
/opt/anaconda3/envs/teleopit/bin/python scripts/dev/validate_ladder_poses.py path/to/pose.json
```

Exit 0 means the numeric report passed. To see the pose, settle it with `LadderSim` and `PoseViewer.capture`. Edit the pose in MuJoCo and write the commanded joints, not the settled ones.

Do not edit `CONTROLLER_PLAN.md`. Do not put a failed pose in `ladder_poses/`.
