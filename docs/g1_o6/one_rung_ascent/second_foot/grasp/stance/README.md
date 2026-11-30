# Right-foot slip during the three-support hover

The longest measured hover kept both hands on tread 7, the right foot on tread 3, and the left foot airborne for **3.937 s from the 18.240 s brake**. The first failed native sample was 22.177 s. Right-foot slip reached 25.87 mm/s with every digit still loaded. The four-second hover target was missed by 63 ms. During the 3.437 s after the initial 0.500 s brake, maximum swing-sole displacement from its 18.740 s position was 4.17 mm. Maximum COM displacement was 8.59 mm. The least-loaded digit carried 1.80 N and the maximum left/right hand slip speeds were 3.19/5.45 mm/s.

| Matched case | First failed sample | First guard |
| --- | ---: | --- |
| Original hover trim | 20.490 s | Right-foot slip, 20.25 mm/s |
| Lower-body trim with right-sole yaw feedback | 20.640 s | Right hand |
| Right ankle compensates inward sole tilt | 20.987 s | Right-foot slip |
| All 41 actuators share sole-yaw and hand-force regulation | 22.000 s | Left ring loses loaded contact |
| Same controller with a separate late grip preview | 22.040 s | Left hand |
| All 41 actuators also regulate the sole normal | **22.177 s** | Right-foot slip, 25.87 mm/s |

### Why the right foot slips

In the unchanged hover, the loaded right-sole patches sit along the front edge of the tread, at fore–aft coordinate −40 mm. At 20.490 s a 32 N patch at lateral coordinate −217.8 mm slid at −20.0 mm/s in world x. A 67 N patch at −41.0 mm slid in the opposite direction at +7.6 mm/s. The sole’s world yaw velocity rose in magnitude from 0.098 rad/s at 18.740 s to 0.159 rad/s at the first failure. The opposing patch velocities identify twisting on the tread edge. The plantar normal also tilted toward negative world x. [Baseline contact geometry, vectors and forces](baseline_patches.json)

A 40 ms finite-difference probe from 19.240 s found that +0.005 rad right hip yaw, +0.005 rad right ankle pitch or −0.005 rad waist yaw reduced predicted right-foot slip from 11.32 to 11.22, 11.16 and 11.13 mm/s, respectively. Fixed offsets along this direction reduced the local slip and lost the right hand earlier. Feedback therefore includes the contact-normal forces for all ten digits as well as right-sole yaw, COM, both sole sites and both wrists. The level-sole variant also gradually brings the inward component of the right sole normal toward zero. It still lost the right foot at the tread edge. The worst patch was 44.31 N at (−40.0, −169.7, +19.1) mm in the tread frame and carried 25.87 mm/s of tangential velocity. [Contact patches of the longest run](stance_patches.json) · [Native 1 ms trajectory](hover_trace.npz) · [All follow-up outcomes](cases.json)

### Replay and integration

The first 912 commands are identical to the published lower-launch prefix. The next 25 commands brake the swing using the existing hover controller. The first stance correction is at 18.740 s. After this boundary, 100 ms native forecasts measure the response to bounded changes in all 41 servo targets. The native execution retains the original 1 ms timestep, 20 ms command interval, actuator limits, couplings and contact guards.

The reusable controllers in [g1_o6_second_foot_stance.py](../../../../../../scripts/g1_o6_second_foot_stance.py) accept the same measured stage and capture state as HoverControl. FullStance is the yaw and grasp-force controller used for integrated path tracking. LevelSoleStance also regulates tilt and produced the longest standalone hover. Both accept an optional world XYZ swing target. Integration can update the existing held servo targets and COM/sole references before each call. Check every new integrated path with the native verifier.

```python
from scripts.g1_o6_second_foot_stance import FullStance, LevelSoleStance

control = FullStance(stage, data, route=None, yaw_gain=5.0)
command = control.command(data, k)  # k = 0 at the 18.240 s capture
```

Starting from the repository root, compare the generators with the frozen commands and reintegrate the longest native run.

```powershell
$run = "docs/g1_o6/one_rung_ascent/second_foot/grasp/stance"
python -m scripts.g1_o6_second_foot_stance "$run/full_stance_segment.npz"
python -m scripts.g1_o6_second_foot_stance --level-sole "$run/commands.npz"
python -m scripts.g1_o6_ascent_native_record "$run/commands.npz" --out outputs/g1_o6/second_foot_c/stance/native_plane
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/second_foot_c/stance/native_plane --out outputs/g1_o6/second_foot_c/stance/native_plane
```

The [yaw-only commands](full_stance_segment.npz) cover the 189 intervals after the brake starts. The [complete level-sole commands](commands.npz) include all applied targets and boundary states from the measured lower launch through the full interval containing the first violation.

The yaw-only generator reproduced 189 commands bit for bit. The level-sole generator reproduced 197 commands bit for bit. Both comparisons covered all 41 actuator targets and included the complete command interval containing the first violation.

The independent native checker returned **FAIL** at 22.177 s for right-foot slip. Signed upward right-foot force was +312.16 N. It reproduced every position, velocity and vertical load for all 22,180 physics samples exactly. The 29,180 assistance checks and original motor slew limits passed. [Independent verification](verification.json) · [Recording receipt](recording.json) · [Archive hashes](SHA256SUMS)
