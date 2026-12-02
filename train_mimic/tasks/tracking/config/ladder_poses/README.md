# Ladder poses the environment samples

Training draws one of these uniformly at reset. The bank is `LADDER_POSE_BANK` in `train_mimic/tasks/tracking/config/ladder_init.py`: the seed keyframe first, then every `*.json` in this directory, in filename order. A new file is picked up on the next run. Rung numbers are 0-based. A free hand or a lifted foot uses rung `-1` and is not latched.

The sentences still to add are at the bottom. The full wish list is `train_mimic/configs/mid_climb_poses.md`.

## Sampled

| | File | Description |
| --- | --- | --- |
| 0 | seed keyframe in `ladder_init.py` | Arms uncrossed. Both hands holding rung 7, both feet planted on rung 3, knees nearly straight, torso following the rail. Neither hand is welded. This is the robot default. |
| 1 | `arms_crossed_left_hand_right_side_rung9_right_hand_free_left_between_8_and_9_both_feet_rung4.json` | Arms crossed. Left hand latched on the right side of rung 9, right hand free on the left between rungs 8 and 9, both feet planted on rung 4. |
| 2 | `arms_crossed_rung8_feet4.json` | Arms crossed. Left hand latched on the right side of rung 8, right hand latched on the left side of rung 8, both feet planted on rung 4. |
| 3 | `arms_one_side_cross_left_hand_own_side_rung8_right_hand_left_side_rung9_both_feet_rung4.json` | Arms crossed on one side. Left hand latched on its own side of rung 8, right hand crossed over and latched on the left side of rung 9, both feet planted on rung 4. |
| 4 | `arms_uncrossed_both_hands_free_beside_hips_torso_leaned_in_both_feet_rung5.json` | Arms uncrossed. Both hands free and open beside the hips, torso leaned into the ladder, both feet planted on rung 5. |
| 5 | `arms_uncrossed_both_hands_free_between_rungs_8_and_9_both_feet_rung4_chest_close.json` | Arms uncrossed. Both hands free between rungs 8 and 9, both feet planted on rung 4, chest close to the rungs. |
| 6 | `arms_uncrossed_both_hands_rung10_straight_arms_both_feet_rung5_body_extended.json` | Arms uncrossed. Both hands latched on rung 10 with straight arms, both feet planted on rung 5, body extended. |
| 7 | `arms_uncrossed_both_hands_rung8_left_foot_rung4_right_foot_lifted_toward_rung5.json` | Arms uncrossed. Both hands latched on rung 8, left foot planted on rung 4, right foot lifted toward rung 5. |
| 8 | `arms_uncrossed_both_hands_rung8_left_foot_rung4_right_knee_lifted_clearing_rung5.json` | Arms uncrossed. Both hands latched on rung 8, left foot planted on rung 4, right knee lifted high so the foot clears rung 5. |
| 9 | `arms_uncrossed_both_hands_rung8_right_foot_rung4_left_foot_lifted_toward_rung5.json` | Arms uncrossed. Both hands latched on rung 8, right foot planted on rung 4, left foot lifted toward rung 5. |
| 10 | `arms_uncrossed_left_hand_rung10_right_hand_rung9_both_feet_rung5_hips_toward_left_rail.json` | Arms uncrossed. Left hand latched on rung 10, right hand latched on rung 9, both feet planted on rung 5, hips shifted toward the left rail. |
| 11 | `arms_uncrossed_left_hand_rung9_right_hand_free_between_8_and_9_both_feet_rung4.json` | Arms uncrossed. Left hand latched on rung 9, right hand free between rungs 8 and 9, both feet planted on rung 4. |
| 12 | `arms_uncrossed_right_hand_rung8_left_hand_free_between_7_and_8_right_foot_lifted_left_foot_rung4.json` | Arms uncrossed. Right hand latched on rung 8, left hand free between rungs 7 and 8, right foot lifted toward rung 5, left foot planted on rung 4. |
| 13 | `arms_uncrossed_right_hand_rung9_left_hand_free_reaching_toward_rung10_both_feet_rung4.json` | Arms uncrossed. Right hand latched on rung 9, left hand free and reaching toward rung 10, both feet planted on rung 4. |
| 14 | `left_foot_lifted_right_hand_back.json` | Arms uncrossed. Left hand latched on rung 8, right hand free and pulled back off the ladder, left foot lifted, right foot planted on rung 4. |
| 15 | `staggered_left_high.json` | Arms uncrossed. Left hand latched on rung 9, right hand latched on rung 8, left foot planted on rung 5, right foot planted on rung 4. |
| 16 | `arms_uncrossed_both_hands_rung8_both_feet_rung4_torso_upright.json` | Arms uncrossed. Both hands latched on rung 8, both feet planted on rung 4, torso upright. |
| 17 | `arms_uncrossed_right_hand_rung9_left_hand_rung8_right_foot_rung5_left_foot_rung4.json` | Arms uncrossed. Right hand latched on rung 9, left hand latched on rung 8, right foot planted on rung 5, left foot planted on rung 4. |
| 18 | `arms_crossed_both_hands_rung7_left_foot_rung3_right_foot_lifted_toward_rung4.json` | Arms crossed. Both hands latched on rung 7, left foot planted on rung 3, right foot lifted toward rung 4. |
| 19 | `arms_uncrossed_both_hands_rung8_right_foot_rung4_left_knee_lifted_clearing_rung5.json` | Arms uncrossed. Both hands latched on rung 8, right foot planted on rung 4, left knee lifted high so the foot clears rung 5. |
| 20 | `arms_uncrossed_right_hand_rung10_left_hand_rung9_both_feet_rung5_hips_toward_right_rail.json` | Arms uncrossed. Right hand latched on rung 10, left hand latched on rung 9, both feet planted on rung 5, hips shifted toward the right rail. |
| 21 | `arms_one_side_cross_right_hand_own_side_rung8_left_hand_right_side_rung9_both_feet_rung4.json` | Arms crossed on one side. Right hand latched on its own side of rung 8, left hand crossed over and latched on the right side of rung 9, both feet planted on rung 4. |
| 22 | `arms_uncrossed_both_hands_rung9_left_foot_rung5_right_foot_hanging_below_rung5.json` | Arms uncrossed. Both hands latched on rung 9, left foot planted on rung 5, right foot hanging below rung 5 and not yet placed. |
| 23 | `arms_uncrossed_both_hands_free_between_rungs_7_and_8_left_foot_rung3_right_foot_lifted_toward_rung4_torso_leaned_in.json` | Arms uncrossed. Both hands free between rungs 7 and 8, left foot planted on rung 3, right foot lifted toward rung 4, torso leaned into the ladder. |
| 24 | `arms_uncrossed_both_hands_rung8_both_feet_rung4_chest_turned_left.json` | Arms uncrossed. Both hands latched on rung 8, both feet planted on rung 4, chest turned toward the left rail. |
| 25 | `arms_uncrossed_left_hand_rung9_right_hand_rung8_right_foot_rung5_left_foot_rung4.json` | Arms uncrossed. Left hand latched on rung 9, right hand latched on rung 8, right foot planted on rung 5, left foot planted on rung 4. |
| 26 | `arms_crossed_right_hand_left_side_rung9_left_hand_free_right_between_8_and_9_both_feet_rung4.json` | Arms crossed. Right hand latched on the left side of rung 9, left hand free on the right between rungs 8 and 9, both feet planted on rung 4. |
| 27 | `arms_uncrossed_right_hand_rung9_left_hand_free_between_8_and_9_both_feet_rung4.json` | Arms uncrossed. Right hand latched on rung 9, left hand free between rungs 8 and 9, both feet planted on rung 4. |
| 28 | `arms_uncrossed_left_hand_rung8_right_hand_free_between_7_and_8_left_foot_lifted_right_foot_rung4.json` | Arms uncrossed. Left hand latched on rung 8, right hand free between rungs 7 and 8, left foot lifted toward rung 5, right foot planted on rung 4. |
| 29 | `arms_uncrossed_left_hand_rung9_right_hand_free_reaching_toward_rung10_both_feet_rung4.json` | Arms uncrossed. Left hand latched on rung 9, right hand free and reaching toward rung 10, both feet planted on rung 4. |
| 30 | `arms_uncrossed_right_hand_rung8_left_hand_free_pulled_back_right_foot_lifted_left_foot_rung4.json` | Arms uncrossed. Right hand latched on rung 8, left hand free and pulled back off the ladder, right foot lifted, left foot planted on rung 4. |
| 31 | `arms_crossed_both_hands_rung7_right_foot_rung3_left_foot_lifted_toward_rung4.json` | Arms crossed. Both hands latched on rung 7, right foot planted on rung 3, left foot lifted toward rung 4. |
| 32 | `arms_uncrossed_both_hands_rung9_right_foot_rung5_left_foot_hanging_below_rung5.json` | Arms uncrossed. Both hands latched on rung 9, right foot planted on rung 5, left foot hanging below rung 5 and not yet placed. |
| 33 | `arms_uncrossed_both_hands_free_between_rungs_7_and_8_right_foot_rung3_left_foot_lifted_toward_rung4_torso_leaned_in.json` | Arms uncrossed. Both hands free between rungs 7 and 8, right foot planted on rung 3, left foot lifted toward rung 4, torso leaned into the ladder. |
| 34 | `arms_uncrossed_both_hands_rung8_both_feet_rung4_chest_turned_right.json` | Arms uncrossed. Both hands latched on rung 8, both feet planted on rung 4, chest turned toward the right rail. |
| 35 | `arms_uncrossed_right_hand_rung9_left_hand_rung8_left_foot_rung5_right_foot_rung4.json` | Arms uncrossed. Right hand latched on rung 9, left hand latched on rung 8, left foot planted on rung 5, right foot planted on rung 4. |
| 36 | `arms_uncrossed_both_hands_rung10_arms_up_left_foot_rung5_right_foot_lifted.json` | Arms uncrossed. Both hands latched on rung 10 with arms raised up, left foot planted on rung 5, right foot lifted. |
| 37 | `arms_uncrossed_both_hands_rung10_arms_up_right_foot_rung5_left_foot_lifted.json` | Arms uncrossed. Both hands latched on rung 10 with arms raised up, right foot planted on rung 5, left foot lifted. |
| 38 | `arms_uncrossed_left_hand_rung10_right_hand_free_high_left_foot_rung5_right_foot_lifted.json` | Arms uncrossed. Left hand latched on rung 10, right hand free and raised high overhead, left foot planted on rung 5, right foot lifted. |
| 39 | `arms_uncrossed_right_hand_rung10_left_hand_free_high_right_foot_rung5_left_foot_lifted.json` | Arms uncrossed. Right hand latched on rung 10, left hand free and raised high overhead, right foot planted on rung 5, left foot lifted. |
| 40 | `arms_uncrossed_both_hands_rung9_arms_up_left_foot_rung4_right_foot_lifted_toward_rung5.json` | Arms uncrossed. Both hands latched on rung 9 with arms raised up, left foot planted on rung 4, right foot lifted. |
| 41 | `arms_uncrossed_both_hands_rung9_arms_up_right_foot_rung4_left_foot_lifted_toward_rung5.json` | Arms uncrossed. Both hands latched on rung 9 with arms raised up, right foot planted on rung 4, left foot lifted. |
| 42 | `arms_uncrossed_both_hands_free_raised_high_between_9_and_10_left_foot_rung4_right_foot_lifted.json` | Arms uncrossed. Both hands free and raised high overhead, left foot planted on rung 4, right foot lifted. |
| 43 | `arms_uncrossed_both_hands_free_raised_high_between_9_and_10_right_foot_rung4_left_foot_lifted.json` | Arms uncrossed. Both hands free and raised high overhead, right foot planted on rung 4, left foot lifted. |
| 44 | `arms_uncrossed_both_hands_free_beside_hips_torso_leaned_in_left_foot_rung5_right_foot_lifted.json` | Arms uncrossed. Both hands free beside the hips, torso leaned into the ladder, left foot planted on rung 5, right foot lifted. |
| 45 | `arms_uncrossed_both_hands_free_beside_hips_torso_leaned_in_right_foot_rung5_left_foot_lifted.json` | Arms uncrossed. Both hands free beside the hips, torso leaned into the ladder, right foot planted on rung 5, left foot lifted. |
| 46 | `arms_uncrossed_both_hands_free_between_8_and_9_left_foot_rung4_right_knee_lifted_high.json` | Arms uncrossed. Both hands free between rungs 8 and 9, left foot planted on rung 4, right leg lifted off rung 4. |
| 47 | `arms_uncrossed_both_hands_free_between_8_and_9_right_foot_rung4_left_knee_lifted_high.json` | Arms uncrossed. Both hands free between rungs 8 and 9, right foot planted on rung 4, left leg lifted off rung 4. |
| 48 | `arms_uncrossed_left_hand_rung9_right_hand_free_between_8_and_9_left_foot_rung4_right_knee_lifted_high.json` | Arms uncrossed. Left hand latched on rung 9, right hand free between rungs 8 and 9, left foot planted on rung 4, right leg lifted off rung 4. |
| 49 | `arms_uncrossed_right_hand_rung9_left_hand_free_between_8_and_9_right_foot_rung4_left_knee_lifted_high.json` | Arms uncrossed. Right hand latched on rung 9, left hand free between rungs 8 and 9, right foot planted on rung 4, left leg lifted off rung 4. |
| 50 | `arms_uncrossed_both_hands_rung8_arms_up_left_foot_rung3_right_foot_lifted_toward_rung4.json` | Arms uncrossed. Both hands latched on rung 8 with arms raised up, left foot planted on rung 3, right foot lifted. |
| 51 | `arms_uncrossed_both_hands_rung8_arms_up_right_foot_rung3_left_foot_lifted_toward_rung4.json` | Arms uncrossed. Both hands latched on rung 8 with arms raised up, right foot planted on rung 3, left foot lifted. |
| 52 | `arms_uncrossed_both_hands_free_raised_high_between_9_and_10_both_feet_rung5.json` | Arms uncrossed. Both hands free and raised high overhead, both feet planted on rung 5, body extended. |
| 53 | `arms_uncrossed_left_hand_rung10_right_hand_free_reaching_toward_rung10_both_feet_rung5.json` | Arms uncrossed. Left hand latched on rung 10, right hand free and raised high reaching toward rung 10, both feet planted on rung 5. |
| 54 | `arms_uncrossed_right_hand_rung10_left_hand_free_reaching_toward_rung10_both_feet_rung5.json` | Arms uncrossed. Right hand latched on rung 10, left hand free and raised high reaching toward rung 10, both feet planted on rung 5. |

## Not sampled yet

All sentences in `mid_climb_poses.md` are currently sampled.

When a pose is added or removed, update this list in the same change.
