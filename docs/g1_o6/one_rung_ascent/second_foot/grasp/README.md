# Why the supporting left hand first fails

Three independent simulations replayed the seven-second preparation, the measured lower launch and the archived commands. At the 18.820 s comparison boundary, positions and velocities matched the archived state exactly. Each run then executed its own commands at 20 ms intervals and recorded the contacts every 1 ms. The time labels follow the native recorder's pre-step clock.

![Digit normal forces, pad velocity and slip around the first lost support](first_failure.png)

| Command stream | First invalid native sample | Lost digit | Last loaded sample | Torque at loss / 0.350 Nm limit | Left hand / right foot slip at loss | Left hand slip on recontact, 1 ms later |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Earlier advance | 19.451 s | Left index | 4.600 N | 0.350 Nm | 2.88 / 16.05 mm/s | 44.24 mm/s |
| Whole-body control | 19.566 s | Left ring | 3.365 N | 0.235 Nm | 7.38 / 17.31 mm/s | 34.41 mm/s |
| Whole-body with +0.020 rad ring closure | 19.566 s | Left ring | 3.604 N | 0.294 Nm | 7.42 / 17.31 mm/s | 42.74 mm/s |

On the whole-body control the last ring contact lay on the upper face, 12.82 mm inside the nearest tread edge. Its final normal pointed upward. The contact point on the digit was moving away from the rung at 2.40 mm/s along that normal and tangentially at 5.10 mm/s. The ring had zero contacts at 19.566 s. The other four left digits all stayed loaded, including the thumb at 16.72 N. The right hand and right foot still passed their anchor guards. On the earlier advance the last index contact was 13.25 mm inside the nearest edge and already at its actuator torque limit. In all three runs the digit regained contact in the following 1 ms sample, when left-hand slip crossed 20 mm/s. The recorded loss of continuous opposition disqualifies each candidate at the earlier event. These samples identify the first failed guard. They do not establish the physical cause of the brief separation.

## Ring-only sensitivity and integration command

At 19.300 s the ring target began a sustained decrease. Signed, smooth target offsets were tested on copies of the same state. All five offsets first lost a left digit at 19.566 s within the 19.480–19.579 s sensitivity window.

| Applied plateau offset (rad) | −0.020 | −0.005 | 0 | +0.005 | +0.020 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left ring load at 19.540 s (N) | 4.058 | 4.132 | 4.167 | 4.202 | 4.245 |

Positive closure gave the largest measured force improvement at +0.020 rad. Only the left ring MCP pitch target changed. For integer tick i from launch, add 0.020 u²(3−2u) rad to the published ring request, with u = clip((i−965+1)/8, 0, 1). The first change occurs at 19.300 s and the plateau begins at 19.440 s. Apply the joint limits and 0.020 rad/tick limit against the previously executed target. At the nominal failure timestamp the change raised the requested and executed target from 1.379017 to 1.399017 rad. Encoder angles were 1.298572 and 1.298807 rad respectively. Positive closure increased the force before contact loss and increased slip during recontact. A further integration test should examine whether arm and body motion can reduce the normal separation speed with all three anchors valid.

The 41-column [executed command archive](ring_commands.npz) includes the actual final boundary at 19.580 s. The [time-indexed offset](ring_delta.npz) provides only the changed actuator. The [first-sample comparison](comparison.json) gives the parent hashes and both hands' digit loads. The [control](nominal.npz), [ring-only](ring.npz) and [earlier advance](advance.npz) traces include per-actuator targets, encoders, torque and headroom, per-digit contact counts, normal loads, force-weighted normals, contact positions and velocity, distal-tip positions in the tread frame, support forces and anchor slip. Undefined contact normals and velocities are stored as NaN in the arrays and null in JSON. Support order and actuator names are stored in each archive. No unintended loaded pair or applied external force appeared at the first failure.

The independent verifier returned **FAIL** for the corrected stream. Its first violation was left-hand opposition at 19.566 s with the ring missing. All 19,580 recorded positions, velocities and vertical loads matched exactly. The original slew limits passed and all 26,580 assistance checks passed, including preparation. The right-foot transfer remained confirmed. [Independent verification](verification.json) · [Recorder receipt](recording.json)

## Reproduction and action log

Run from the repository root with the project environment. The following sequence checks the shared state, measures sensitivity, reintegrates each branch, exports the E3 additive command and renders the plot.

```powershell
$experiment = "docs/g1_o6/one_rung_ascent/second_foot/grasp"
python "$experiment/sensitivity.py"
python "$experiment/diagnose.py"
python "$experiment/export.py"
python "$experiment/plot.py"
python -m scripts.g1_o6_ascent_native_record "$experiment/ring_commands.npz" --out outputs/g1_o6/second_foot_c/verified
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/second_foot_c/verified --out outputs/g1_o6/second_foot_c/verified
```

The geometry, O6 couplings, torque and friction settings come from the archived G6 fixture. The comparison starts from commit `e65749bc941c23b1d69f6154e821f20d4a12ff18`. The nominal and advance streams were selected from the earlier experiments. No candidate controller participates in the independent native contact check.
