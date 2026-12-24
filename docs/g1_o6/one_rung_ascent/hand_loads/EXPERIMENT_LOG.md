# Experiment log

**Measure the published ascent.** Replayed the original 58.040 s trajectory from the lower launch and decomposed native contact loads by segment. Compared all 2,903 archived position and velocity boundaries, all 41 motor torques and the wrist sensors against an independent implementation. The largest disagreement in digit normals was 3.6 × 10⁻¹⁵ N.

**Unload the right wrist during the left-foot transfer.** During the original trial the right yaw drive saturated for 794 ms. Shifted both wrist targets toward their measured positions during the load transfer. A 20 ms forward simulation estimated right yaw effort, and the controller backed off the yaw position target before reaching 5 N·m. The measured peak in the delivered run was 4.968 N·m with 0.000 s at the limit.

**Unload the left little finger during the left-foot transfer.** From 17.800 to 18.480 s the left little-finger flexion target changed by up to −0.115 rad and left wrist roll by up to +0.040 rad. These target changes let the little finger carry less vertical load while the left foot passed the rung. In a replay with the preceding commands the little-finger distal normal peaked at 31.56 N. In the revised ascent it peaked at 22.75 N. Screened the rest of the trajectory again because the modified contact changed the subsequent free-body motion.

**Maintain the left foot clearance.** A first lower-load run dipped to 4.436 mm during traverse. A 1.5 mm upward target pulse through the six left leg motors raised the foot before landing. Verified minimum across the delivered left-foot traverse was 9.233 mm.

**Take impact out of the right-hand approach.** Curled the right little finger ahead of first rung-8 contact. Predicted the next command period and adjusted finite hand and arm servo targets when the opposite thumb, other fingers or sole contact approached loss. Verified the full six-encoder opening before retreat. Adding a 60 ms acquisition dwell on the new right grasp preserved support during the subsequent left-hand release.

**Approach with the left hand.** Changed the lateral approach and little-finger flexion around first touch and recoil. Checked proximal and distal links separately. One soft closure improved fingertip readings while transferring an 81 N impact to the index proximal link. The final choice used the complete link and wrist measurements.

**Protect the index proximal link.** On the corrected lower-launch route, shifted the left index MCP target by up to +0.080 rad between 39.000 and 39.800 s. Measured the whole hand during acquisition and restored the original target after contact. The published run reached 500 continuous valid destination samples at 40.368 s.

**Settle on the feet.** The first revised trajectory reached the correct rungs but ended at 5.077° of pelvis rotation. Starting at 56.520 s, changed both shoulder pitch targets by −0.020 rad and left hip yaw by +0.012 rad over 0.20 s. All 41 position targets stayed constant for the final 2.82 s, from 56.700 through 59.520 s. The pelvis and every limb remained free to move under gravity and contact. Over the final two seconds, pelvic rotation relative to launch reached 4.93° against the 5° acceptance limit. Verified continuous five-digit opposition on both hands and both loaded soles for the last 2,000 native samples. Reported signed vertical reactions separately from mount-force magnitude and digit compression.

**Check force, travel and speed limits.** Compared measured wrist angles with the compiled G1 limits and contact measurements with Linkerbot’s O6 fingertip figures. A separate 0.66 rad/s thumb-target constraint lost left middle-finger support at 9.153 s. The simulator still measures up to 3.01° of thumb overtravel. The published run is a simulation result.

**Reproduce the entire ascent.** The native recorder integrated each 20 ms target in 1 ms steps. An independent integrator started at the lower launch, checked all transfer and zero-assistance gates, and reproduced every recorded position, velocity and vertical load. It also checked the preparation and all ten internal O6 couplings.

**Review the replay.** Rendered the whole robot and both hands from native states. The frame count, final sampled timestamp and SHA-256 linkage between the recording, independent verification and MP4 were checked.

**Check the code and workspace.** Ran the three new load-audit tests, 30 existing native verification and replay tests, and Ruff. Test cases include a corrupt terminal state, opposing force cancellation, injected assistance, off-clock target changes and an observed failed transfer. Crapper, Dryer and Mutator executables were unavailable. Recovered scratch space using lossless NTFS compression on two ignored test-scene caches, verified their file hashes and packed existing Git objects.

## Contact changes tested during the ascent

During the left-foot transfer, the left little-finger position target alone could relieve the pad only so far before a supporting grasp failed. Each variant below used the same lower-launch state and 1 ms checks for support until 19.200 s or first failure. The offsets reached their full values at 18.010 s and returned to zero at 18.480 s.

| Left little-finger target offset (rad) | Left wrist roll offset (rad) | Peak left little-finger distal normal (N) | Peak right yaw drive (N·m) | Result in the test window |
| ---: | ---: | ---: | ---: | --- |
| 0.000 | 0.000 | 31.56 | 4.894 | All three supports held |
| −0.075 | 0.000 | 28.37 | 4.927 | All three supports held |
| −0.140 | 0.000 | 24.63 until failure | 4.278 until failure | A supporting grasp failed at 18.052 s |
| −0.115 | +0.040 | 22.75 | 4.968 | All three supports held |
| −0.070 | +0.080 | 20.89 | 5.000 | Right yaw reached its torque limit |

During the later left-hand opening, delaying the thumb, index and middle flexion targets lowered the largest distal resultant in the 33.340–35.140 s window to 20.59 N. Wrist force rose to 42.68 N in that window. Testing wrist displacement along the measured rung reaction also left force on the little finger. The delivered trajectory prioritizes reducing both wrist peaks and the distal normal across the complete ascent.

The physical thumb joints reached their largest extensions during the left-foot transfer. Both flexion drives were already at their maximum modeled closing torque at those instants. The simulated passive joints still crossed their stops. In the 17.880–18.500 s test, adding up to 0.16 rad of closing target to both thumb motors reproduced every original 20 ms position boundary exactly. Both motors already supplied +0.35 N·m throughout all 620 native samples. A paired −0.025 rad change in thumb yaw caused a supporting grasp failure at 18.168 s. Hardware allowances for the remaining thumb excursion and tangential contact loads remain unverified.

[Native gates](ascent_verification.json) · [Measured hand loads and rotations](hand_load_audit.json) · [Four support reactions](support_loads.json) · [Replay](ascent.mp4)
