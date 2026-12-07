# Finger limits during the floating one-rung ascent

The left little finger met its force criterion. The right thumb still overextended. Both hands reached rung 8 and both feet reached rung 3. The four transfers and the two-second terminal stance passed independent verification. [Replay](ascent.mp4) · [Native verification](ascent_verification.json) · [Experiment log](EXPERIMENT_LOG.md)

## Hand measurements

The maximum rung reaction on the left little finger fell from 41.08244 N to **24.53632 N** at 38.770 s. Each 1 ms sample includes the world-frame vector sum of normal and frictional reactions across its links. The peak on the distal link was 24.53632 N. [Native hand and wrist audit](hand_load_audit.json)

| Right thumb axis | Compiled range (°) | Measured range (°) | Time outside (s) |
| --- | ---: | ---: | ---: |
| CMC pitch | 0.00 to 33.23 | -1.1037 to 13.2753 | 25.883 |
| CMC yaw | 0.00 to 77.92 | 0.2762 to 67.2138 | 0.000 |
| IP | 0.00 to 61.88 | -2.0526 to 24.6909 | 25.883 |

The largest right-thumb excursion was 2.05258° at 18.911 s. The previous ascent reached 3.00677° at 18.123 s.

The right thumb IP stayed outside its range for a cumulative 25.883 s, down from 39.507 s. A separate 27.100 s trajectory kept all three joints in range through both foot transfers and a measured right-hand release. Its left little finger peaked at 21.786 N. [Right-hand release measurements](EXPERIMENT_LOG.md#right-hand-release-with-both-finger-limits-satisfied)

![Full ascent comparison of left little-finger force and right thumb IP extension](finger_limits.png)

## Final support loads

Vertical reactions on the robot were averaged from 57.520 to 59.520 s. Positive is upward. Modeled body weight was 334.34 N. Changes use the previous published ascent’s final two seconds. [Previous ascent](../hand_loads/README.md)

| Support | Final mean (N) | Body weight (%) | Change (N) | Change (pp of body weight) |
| --- | ---: | ---: | ---: | ---: |
| Left hand | 4.969 | 1.486 | +0.831 | +0.249 |
| Right hand | 2.617 | 0.783 | +1.660 | +0.497 |
| Left foot | 120.279 | 35.975 | +1.819 | +0.544 |
| Right foot | 206.473 | 61.756 | -4.311 | -1.289 |

The replay matched all 2,977 command boundaries. Applied generalized forces, external body forces and floating-root actuation were zero across the seven-second preparation and 59.52 s ascent. [Recording receipt](ascent_recording.json) · [Video receipt](ascent_video.json)

## Wrist loads and contact cross-check

Peak resultant loads at the wrist mounts include all three sensor axes.

| Wrist | Previous force (N) | Revised force (N) | Previous moment (N·m) | Revised moment (N·m) |
| --- | ---: | ---: | ---: | ---: |
| Left | 23.95 | 42.72 | 3.15 | 4.75 |
| Right | 47.06 | 41.66 | 5.60 | 5.16 |

An independent contact sum over every external geometry measured 24.53632 N on the entire left little finger. The largest single external contact was 24.53632 N. [External-contact cross-check](external_contact_check.json)

## Replay and check

From the repository root, open the Viser replay or rerun the measurements.

```sh
python -m scripts.view.view_one_rung_ascent docs/g1_o6/one_rung_ascent/finger_limits --viser
python -m scripts.g1_o6_ascent_native_record docs/g1_o6/one_rung_ascent/finger_limits/ascent_commands.npz --out outputs/g1_o6/finger_limits
python -m scripts.g1_o6_ascent_native_verify outputs/g1_o6/finger_limits --out outputs/g1_o6/finger_limits
python -m scripts.g1_o6_ascent_hand_loads docs/g1_o6/one_rung_ascent/finger_limits/ascent_commands.npz outputs/g1_o6/finger_limits --require-finger-limits
```

For this archive the ascent verifier returns `PASS`. The final command writes the force and travel measurements and exits with status 1 because the right thumb crossed its pitch and IP lower limits.
