# Two foot transfers from the measured G6 launch

**Both feet climbed from tread 2 to tread 3 in one unassisted simulation.** The right foot confirmed at 10.125 s and the left at 22.786 s. Both hands retained opposition on tread 7. The robot then shifted 19.37 N onto the newly landed foot and returned it to within 0.10 N of a matched hold. The right and left hands then transferred to tread 8, confirmed at 33.120 s and 40.137 s. The complete lower-launch replay also passed the two-second terminal pose and load checks. [Watch the measured landing and hold](hold/native.mp4) · [Matched weight shift](balance/load/README.md) · [Right-hand results](grasp/raised_reach/README.md)

## Milestones

| Check | Measured result |
| --- | --- |
| Original kinematic reference | **Pass.** The full 76.60 s reference passes all 76,601 geometry samples and all 3,831 quasi-static samples. [Reference](../trajectory.npz) · [Geometry](../kinematic_check.json) · [Force screen](../screen.json) |
| Measured right foot 2 → 3 | **Pass.** First destination load at 9.607 s, confirmed at 10.125 s. Minimum traverse clearance 10.46 mm. |
| Measured left foot 2 → 3 | **Pass.** Unloaded at 17.120 s, released the source at 17.731 s, cleared at 17.827 s and first loaded the top face at 22.271 s. Minimum traverse clearance 5.14 mm. All three anchors persisted throughout each foot transfer. |
| Second-foot load acceptance | **Pass.** Four supports stayed valid from 22.287 through 25.619 s, 3.333 s total. The 500th stable sample carried 32.04 N on the left foot. The run then held for another 2.833 s. [Events and loads](hold/endpoint.json) |
| Reversible weight shift after 2 s | **Pass.** Relative to a matched hold, the left foot gained 19.37 N, the right foot shed 19.34 N and the COM moved 1.46 mm toward the left foot. Left-foot tracking error was 1.02 N RMS against a 20 N request. [Measurements](balance/load/comparison.json) |
| Right hand 7 → 8 | **Pass.** The left hand retained opposition, both feet retained their top contacts and right-hand opposition on 8 reached the 500 ms criterion at 33.120 s. [Raised-stance experiments](grasp/raised_reach/README.md) |
| Full floating ascent and final hold | **Pass.** The left hand transferred to 8. Both hands on 8 and both feet on 3 remained stable for 18.402 s, including the final two-second pose window. [Full replay](grasp/raised_reach/ascent.mp4) · [Independent check](grasp/raised_reach/ascent_verification.json) |

## Landing and measured load

The new route turned the thigh away from tread 4, advanced the toe over tread 3, then controlled the descent using only the collision mesh directly above the tread. The projected toe crossed the leading edge with at least 5 mm of clearance before the descent began at 22.240 s. The first loaded toe contact at 22.271 s was moving tangentially at 343 mm/s. Settling took 16 ms. The earliest touchdown-only controller subsequently lost the left ring at 22.562 s. Starting feedback on all four contacts at 22.320 s maintained the new load. Adding a thigh-clearance target at 22.940 s prevented the thigh contact seen at 24.016 s in the preceding trial. [First touchdown](touchdown/verification.json) · [Landing and hold](hold/native.mp4) · [Signed reactions over both transfers](support_loads.png)

Body weight is 334.336 N. Loads below are signed upward forces from the rungs on the robot. The hold ran with both hands on 7 and both feet on 3. Each plateau change compares the shifted trial with the unchanged hold at the same native timestamps.

| Support | Final 2 s mean (N) | Mean (% body weight) | Last sample (N) | Matched shift change (N) | Shift (percentage points of body weight) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left hand | 6.97 | 2.09 | 6.20 | −0.236 | −0.071 |
| Right hand | 8.27 | 2.47 | 8.79 | +0.071 | +0.021 |
| Left foot | 31.93 | 9.55 | 32.19 | +19.369 | +5.793 |
| Right foot | 287.15 | 85.89 | 286.82 | −19.341 | −5.785 |

The mean covers all 2,000 samples from 23.620 through 25.619 s. Maximum tangential slip over that window was 1.70, 4.07, 2.55 and 4.33 mm/s respectively, under the 20 mm/s limit. The lightest digit on either hand carried 2.43 N. During the 24.960–25.199 s shift plateau, the left foot carried 51.26 N versus 31.89 N in the control. After the controller returned all offsets to zero, its last 140 samples averaged −0.093 N relative to control. A pressure-only comparison transferred 19.70 N and produced a projected COM change of −0.03 mm. [Four-limb hold measurements](hold/endpoint.json) · [Weight-shift curves](balance/load/weight_shift.png)

## Hand-transfer attempts

The 25.000 s release and closed-hand control share the lower launch, both foot transfers and a completed two-second hold. With upper-hand servo targets aligned to the measured wrists, right-hand source contact was lost at 26.049 s. The left thumb lost opposition at 26.290 s. Adding feedback to the planted hand delayed its loss to 26.322 s. The live closed-hand comparison kept all four contacts through 29.399 s. At 26.322 s the release carried 18.62, 0.00, 125.56, 196.33 N across the left hand, right hand, left foot and right foot. The closed-hand comparison at the same instant carried 6.90, 9.45, 32.11 and 286.12 N. [Watch the native hand release](grasp/upper/hand_release.mp4) · [Capture and trial comparisons](grasp/upper/comparison.json) · [First failed contact](grasp/upper/first_failure.png)

Preloading the left foot to about 140 N before right-hand opening changed which digit failed. Tracking left-wrist orientation after the moving hand lost source contact delayed the middle-finger failure from 28.722 s to 28.760 s. At that first failure the four signed loads were 12.89, 0.00, 139.90 and 180.10 N. At the lower 70 N preload, orientation feedback delayed left-thumb loss by 64 ms. Neither case confirmed measured right-hand opening. [Preload, wrist and COM comparisons](matrix/hand_load_trials.json) · [Reconstructible commands](matrix/hand_load_controls.npz)

At 24.999 s the COM projection was 11.82 mm behind the loaded two-foot support polygon, with the right hand carrying −29.54 N of sideways reaction. A 12 mm forward COM request, coupled to a 115 N left-foot pressure target, allowed right-hand source loss at 28.101 s. The first subsequent failure was loss of the left ring at 28.303 s. The matched zero-offset preparation lost the still-assigned right index at 26.680 s. A 21 mm request brought the thigh into contact with tread 4 at 26.077 s. The raised pose had a COM projection outside the opposite edge. [Support polygons and hand wrenches](balance/load/foot_support_polygon.json) · [Trial commands and outcomes](matrix/hand_load_trials.json)

The body-rise trial lifted the pelvis another 111.70 mm from its attained four-contact stance before the right index lost contact at 25.660 s. Starting the release on that route at 24.900 s cleared the right-hand source at 25.465 s, then lost the left middle finger at 25.529 s. Both feet still carried load. A blended rise brought the pelvis within 0.31 mm of the target height, with 34.67 mm of 3D pelvis error and 62.27 mm of COM error. Its left ring lost contact at 25.721 s. On a more forward-leaning route the right hand came within 186.78 mm of tread 8 before the thumbs collided. Tracking the right wrist and turning the thumb prevented that collision but lost the left ring at 24.623 s. [Forward route and matched control](grasp/upper/forward_comparison.json)

The hold used in the load table ended with pelvis displacement (−7.37, −26.93, +133.90) mm and COM displacement (−3.64, +0.19, +135.17) mm from launch. The full ascent calls for (+96.452, 0, +265.000) mm and a two-second hold on [8, 8, 3, 3]. The original whole-body export remains the kinematic reference. The successful floating route continued from the attained wrists and body pose, then used a separate four-anchor posture adjustment after the last hand transfer. [Rise and reach comparisons](routes/body/README.md) · [Upper-hand diagnostic](../upper_hand_diagnostic/README.md)

## Matched trials and later interventions

The 11 initial matrix cases share the measured lower launch, all 928 initial 20 ms commands and the exact positions and velocities at 18.560 s. Both swing paths begin at 18.820 s. B ramps the right hip roll, ankle roll and waist. C adds 0.020 rad of left-ring closure from 19.300 s. The eight paths lost the left index before C began. Controls that ran long enough to activate C uncovered its separate effect on the ring.

In the table, positive horizontal overlap means the projected sole and tread footprints intersect along the direction of approach. Positive height places the lowest collision vertex above the tread top. Values describe the last valid 1 ms sample. The slip column shows maximum native tangential contact speed on the planted right sole at that sample. The minimum digit force spans all ten required contacts.

| Trial | First failure (s) | First failed check | Fore–aft overlap (mm) | Sole height (mm) | Least digit (N) | Right-foot slip (mm/s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Unchanged | 19.566 | Left ring | -105.4 | -97.7 | 3.36 | 17.39 |
| B only | 19.026 | Left index | -97.5 | -137.9 | 2.43 | 12.30 |
| C only | 19.566 | Left ring | -105.4 | -97.7 | 3.34 | 17.40 |
| Lift and advance | 19.006 | Left index | -69.2 | -161.9 | 2.50 | 12.05 |
| Lift and advance + B | 18.998 | Left index | -69.8 | -163.3 | 2.08 | 11.91 |
| Lift and advance + C | 19.006 | Left index | -69.2 | -161.9 | 2.50 | 12.05 |
| Lift and advance + B + C | 18.998 | Left index | -69.8 | -163.3 | 2.08 | 11.91 |
| Lift first | 19.010 | Left index | -68.5 | -163.7 | 2.54 | 12.14 |
| Lift first + B | 19.002 | Left index | -69.2 | -164.9 | 2.32 | 12.02 |
| Lift first + C | 19.010 | Left index | -68.5 | -163.7 | 2.54 | 12.14 |
| Lift first + B + C | 19.002 | Left index | -69.2 | -164.9 | 2.32 | 12.02 |
| Right foot placed 12 mm medially | 19.534 | Thigh on tread 4 | -30.9 | -120.0 | 3.48 | 15.20 |
| Forward reach from hover | 20.325 | Thigh on tread 4 | +5.4 | -103.9 | 2.25 | 9.12 |
| Late knee and hip flexion | 20.385 | Thigh on tread 4 | -40.4 | -57.1 | 2.53 | 8.78 |
| Turn before lift, delay advance | 21.480 | Thigh on tread 4 | -30.6 | -31.6 | 2.80 | 11.93 |
| Turn, lift and tuck | 21.628 | Right thumb metacarpal against palm | -83.1 | +20.5 | 2.97 | 11.08 |
| Reduce right-hand load and extend | 21.825 | Thigh on tread 4 | -62.8 | +34.1 | 2.80 | 13.17 |
| Clear thigh, lift and advance | 21.300 | Right thumb opposition | -164.9 | +72.0 | 2.60 | 7.95 |
| Toe approach around tread 4 | 22.278 | Thigh on tread 4 | -5.9 | +8.1 | 1.91 | 13.05 |
| Collision-aware toe descent | 22.562 | Left ring after top load at 22.271 | +21.9 | -3.9 | 1.43 | 10.41 |
| Four-contact load control | 24.016 | [Left thigh on tread 4](hold/without_clearance_verification.json) after confirmed landing | +24.0 | -3.4 | 3.18 | 3.50 |
| Load and thigh-clearance control | 25.620 | End of measured hold, both feet on 3 | +24.3 | −5.4 | 3.05 | 3.25 |

The subsequent tests changed a mechanism suggested by an observed failure. The original stance carried the COM 144 mm left of the planted right sole at liftoff. Shifting the right-foot target 12 mm medially with a whole-body compensation preserved the previous transfer, which then confirmed at 10.042 s. Larger 25 mm and 50 mm revisions lost support during that first transfer. Braking the swing at 18.240 s established a quiet three-support state. Active control of right-sole yaw and tilt extended that hover to 3.937 s before right-foot slip at 22.177 s. The hover remained well below tread 3. [Placement replay commands and truth measurements](placement/endpoint.json) · [Balance and impulse](balance/README.md) · [Hover comparisons](balance/hover/README.md) · [Contact patch measurements](grasp/stance/README.md)

From that brake, whole-body target tracking, right-sole yaw feedback and hand load regulation allowed a forward reach with both opposed grasps. At 20.324 s the foot projected 5.43 mm beyond the front edge while the heel was 103.93 mm below the top. The next millisecond loaded the thigh against tread 4. Turning the leg before raising it and delaying the forward reach brought the foot closer to the top. Additional knee flexion traded forward reach for vertical clearance. The highest sole pose and the furthest horizontal reach occurred in separate continuous runs. [Forward reach](native/endpoint.json) · [Turn and lift](turn/endpoint.json) · [Measured high-sole route](routes/high_sole/README.md)

The turn and tuck first lifted the entire sole 5 mm above the tread at 21.544 s. At 21.627 s the lowest point was 20.50 mm above the top and the toe was 83.07 mm behind the front edge. Both opposed grasps and the right-foot contact remained valid. At 21.628 s the native solver measured unintended load between the right thumb metacarpal and the palm. In the higher trajectory the entire foot reached 71.97 mm above the tread, at a fore–aft shortfall of 164.88 mm. Advancing earlier on that elevated route narrowed the deficit to 157.57 mm before the left thigh contacted tread 4. These early approaches identify where the thigh limits forward motion. [Highest-sole replay](high_advance/native.mp4) · [Native measurements](high_advance/endpoint.json) · [Elevated approach comparisons](routes/high_sole/README.md) Reducing the right-hand vertical target from 8 to 2 N while extending the leg after 21.540 s prevented thumb-to-palm contact. The sole reached 34.07 mm above the top at 21.824 s, with 62.78 mm of horizontal deficit. The next sample loaded left thigh mesh 054 on tread 4. All ten digits were loaded and right-foot slip was 13.17 mm/s on the last valid sample. The positive load-target control lost the left index at 21.380 s. [Elevated forward reach replay](approach/native.mp4) · [Endpoint and four loads](approach/endpoint.json)

## Reproduction and evidence

The original 19.560 s command stream reproduced all positions, velocities, vertical reactions and five archive hashes. Its verifier stopped on the missing two-second terminal window. Applying its saved next command lost just the left ring at 19.566 s with 16.72 N still on the thumb. At the same timestamp C increased the last loaded ring reading from 3.365 to 3.604 N and did not delay separation. On the earlier advance it was the left index that unloaded at 19.451 s. [Repeated baseline and continuation receipt](matrix/baseline.json) · [Digit traces](grasp/README.md) · [Wrist intervention](grasp/wrist/README.md)

Both kinematic paths reached distributed tread-top patches in scratch IK, with at least 11.59 mm of whole-leg clearance in traverse. The first path lifted before advancing; the other combined lift and advance with delayed rotation. Both failed under direct native tracking. The side-aware landing controller derives the destination from the compiled tread and was checked against the archived right-foot splices. [Geometry paths and regression](routes/README.md)

Run these commands from the repository root in the project Python environment. For bitwise regeneration of feedback targets use single-threaded BLAS (OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1). The ascent verifier returns exit code 1 for the missing upper-hand terminal hold. Its transfer records give the independent foot results. The touchdown generator restores the selected grasp search’s random state and previous candidate correction. It reproduces all 1,116 applied commands through four-contact capture. The hold generator reproduces all 1,281 commands. The renderer uses the independent report and the identically timed measured states. All runs start in native floating physics at the measured lower launch with the original 7 s preparation.

```sh
python -m scripts.g1_o6_second_foot_matrix docs/g1_o6/one_rung_ascent/second_foot/matrix/commands.npz --out outputs/g1_o6/second_foot_matrix
python -m scripts.g1_o6_second_foot_swing --corridor --check docs/g1_o6/one_rung_ascent/second_foot/corridor/commands.npz --out outputs/g1_o6/second_foot_generator
python -m scripts.g1_o6_second_foot_touchdown docs/g1_o6/one_rung_ascent/second_foot/corridor/commands.npz --check docs/g1_o6/one_rung_ascent/second_foot/touchdown/commands.npz --out outputs/g1_o6/second_foot_descent
python -m scripts.g1_o6_second_foot_hold docs/g1_o6/one_rung_ascent/second_foot/touchdown/commands.npz --clearance-weight 125 --margin .014 --check docs/g1_o6/one_rung_ascent/second_foot/hold/commands.npz --out outputs/g1_o6/second_foot_feedback
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/second_foot/hold/commands.npz --out outputs/g1_o6/second_foot_hold
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/second_foot_hold --out outputs/g1_o6/second_foot_hold
python -m scripts.view.view_native_ascent outputs/g1_o6/second_foot_hold --verification outputs/g1_o6/second_foot_hold/verification.json --out outputs/g1_o6/second_foot_hold/replay.mp4 --foot-detail --wide-clearance
```

[Best-run comparison plot](comparison.png) · [Original first digit-loss plot](grasp/first_failure.png) · [Exact applied matrix commands](matrix/commands.npz) · [Per-case results](matrix/results.json) · [Additional screening outcomes and prefix lengths](matrix/screened.json) · [Screened command suffixes](matrix/screened_controls.npz) · [Screened motion and load samples](matrix/screened_traces.npz) · [Replayed turn and lift commands](turn/commands.npz) · [Artifact SHA-256](SHA256SUMS) · [Experiment log](../WORK_LOG.md)
