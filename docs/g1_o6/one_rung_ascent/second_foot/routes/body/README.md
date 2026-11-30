# Four-support body rise

The floating robot reached 111.70 mm of additional pelvis rise and 94.51 mm of center-of-mass rise after the 23.000 s boundary. Both feet held tread 3 and both hands retained tread 7 throughout the movement. The right index lost contact at 25.660 s. This extends the four-support interval that started at 22.320 s to 3.340 s. The remaining hand transfers and the terminal body pose were incomplete.

| Native result | Last valid sample | Pelvis change, xyz (mm) | COM change, xyz (mm) | Remaining pelvis / COM distance | Remaining pelvis angle | First failure |
|---|---:|---|---|---:|---:|---|
| [Vertical rise](rise/result.json) | 25.659 s | +31.85, +38.83, +111.70 | +11.81, +15.31, +94.51 | 71.24 / 91.39 mm | 37.60° | Right index at 25.660 s |
| [Forward rise](advance/result.json) | 24.455 s | +86.69, +46.90, +90.17 | +53.93, +29.24, +65.08 | 46.34 / 81.09 mm | 19.42° | Right hand base contacted its thumb metacarpal at 24.456 s |

The starting pelvis still needed +99.73, +27.94, +130.39 mm of movement in world xyz toward its final target. The COM needed +95.26, +1.32, +129.02 mm. The pelvis orientation error was 31.68°. At the last valid vertical-rise sample the signed vertical forces for left hand, right hand, left foot and right foot were +5.97, −7.10, +41.89 and +293.45 N. The forward-rise run ended with all ten fingers still in contact.

## Physical transition and replay

Both runs start at the lower launch and reuse the exact four30 controls through 23.000 s. A four-site inverse-kinematics path guided the 29 main body actuator targets. Joint offsets followed a 2.5 s smoothstep. The vertical variant kept the starting horizontal body target and pelvis orientation. The forward variant interpolated all three world coordinates and the rotation toward the ascent target. Each branch kept the donor motor targets for the rest of the body and held the donor's last available command after its archive ended. Native hand-force feedback started at 23.880 s with a 1.8 N reserve on the vertical route and at 23.700 s with a 4 N reserve on the forward route. The floating root was integrated freely.

The two command archives contain absolute 20 ms targets and the resulting native boundary positions and velocities. The final row is a repeated target sentinel. Each `native.npz` contains 1 ms body positions, pelvis orientation, four signed support loads, maximum slip, digit loads and four-support validity through the first failing sample. The saved streams reproduced the original poses, forces, slip and validity exactly at all 2,661 vertical-rise samples and 1,457 forward-rise samples from 23.000 s. The accompanying result files include the command checksums and the last valid forces for each run. [Vertical-rise commands](rise/commands.npz) · [Forward-rise commands](advance/commands.npz)

To reproduce either run, use `python -m scripts.g1_o6_ascent_native_record <commands.npz> --out <directory>` followed by `python -m scripts.g1_o6_ascent_native_verify <directory> --out <verification-directory>`.

## Static geometry

The 51-point reference fixes both wrist mounts and both foot sites to their measured transforms at 23.000 s. At 70% interpolation, the worst site-position error was 0.04 mm, the worst site-angle error was 0.006°, and the left thigh had 46.17 mm of clearance from tread 4. No additional pair touched in that pose. As the body approached its full target, the right shoulder contacted the torso. At the endpoint the left wrist missed by 10.40 mm and the COM missed by 34.22 mm. [Reference poses](anchored_poses.npz) · [Per-pose measurements](anchored_poses.json)

A second solve enforced joint bounds and separated the right shoulder from the torso. The retained configuration held all four site positions within 0.123 mm and their orientations within 0.018°. It had no additional geometric contact, pelvis orientation error of 4.01°, pelvis-position error of 23.35 mm and COM error of 27.78 mm. Both position errors exceed the 20 mm allowance. This calculation used both hands on tread 7. Physical support forces for this endpoint were untested. [Endpoint pose](terminal.npz) · [Endpoint measurements](terminal.json)
