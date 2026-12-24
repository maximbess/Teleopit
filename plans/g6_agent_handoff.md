# Agent handoff — implement the G6 five-point climbing controller

Work in the existing Teleopit-max checkout on pointwise-movement. Implement and test the complete plan, starting with the actual ladder migration. Continue through the milestones without waiting for approval between routine steps. This is an implementation task. Update the checklist as you verify results. Do not stop after writing a plan or scaffolding.

Read these files first, in order.

1. [Priority checklist](o6_five_point_rollout.md) governs scope and order.
2. [Design, implementation and acceptance tests](five_point_sampling.md) specifies the physical controller, generation loop, training and performance experiments.
3. [55-pose inventory](o6_pose_inventory.csv) contains legacy support intent and initial candidate G6 assignments. Every physical validation is pending.

## Starting state

- Preserve the existing working tree. Inspect git status and diffs including untracked files before editing. The previous agent produced these documents and a preliminary sampler in train_mimic/scripts/build_ascent_pairs.py, train_mimic/tasks/tracking/mdp/ascent_pairs.py, train_mimic/tasks/tracking/mdp/body_targets.py, train_mimic/scripts/train_ladder.py and tests/test_ascent_pairs.py. Its 2,489 displacement pairs target the old ladder and omit physical grasp transitions. Keep legacy behavior reproducible. Replace or isolate incompatible parts for G6.
- The physical migration, replay, controller, pose repairs, performance changes and training are pending. Only geometry inspection, candidate mapping and a preliminary sampler test were completed. Verify claimed results independently.
- The source is origin/dex-hand-exp at 66af2e4, under docs/g1_o6/one_rung_ascent. Read README.md, WORK_LOG.md, manifest.json and hand_loads/{README.md,EXPERIMENT_LOG.md,ascent_verification.json}. Use scene.mjb.gz and hand_loads/ascent_commands.npz. Inspect teleopit/sim/ladder_config.py and teleopit/sim/g1_o6_support/scene_contract.py on that ref. Use git show or a separate worktree to inspect and selectively port dependencies. Keep the target branch intact. Do not merge the entire experimental branch.
- On this Mac, /opt/anaconda3/envs/teleopit/bin/python with MuJoCo 3.8.1 loaded the archived MJB and compiled the local spec. Use PYTHONPATH=. and MPLCONFIGDIR=outputs/mpl. Another MuJoCo version failed to load the binary. Check available compute before scheduling training.
- Local legacy teacher and logs are under logs/rsl_rl/g1_ladder_rl/2026-12-02_17-45-41/ including model_50000.pt. The checkpoint is incompatible with a changed observation/action layout without explicit mapping. Local outputs/pose_fit and outputs/pose_work contain useful untracked code. Preserve these files.

## Execute in dependency order

1. Port the coworker's exact G6 ladder and articulated O6 robot into a separately selectable training task in this branch. Use G6 exclusively for new work. Match dimensions, both collision faces, materials, couplings, actuator ordering and timing. Verify compiled geometry and replay the full native preparation and 59.52 s ascent. Compare against the archived verification. Fix the five-point evaluation path that expects rung_progress. Establish a reproducible baseline.
2. Build physical OPEN/GRIP control for each hand. Keep the five weighted targets, 29 body outputs and separate six-servo controller per hand. Use recorded motor profiles, measured grasp success, rung-relative wrist guidance and full contact dynamics. No proxy welds or root assistance. Demonstrate hold, release, retreat, reacquisition and load transfer on each side from a native G6 stance.
3. Port and extend the existing generation loop from outputs/pose_fit/fit_poses.py and batch.py into tracked code. Follow train_mimic/configs/pose_agent_prompt.md where applicable and update obsolete geometry and weld rules. Refit the seed and four representative cases first. Then process the remaining 50. Preserve intent, iterate repairs, render and validate independent restores. Record actual final support mappings separately from candidates. Report all 55 outcomes, including rejected cases and reasons. Never count a geometric candidate as a successful grasp.
4. Integrate the physical task, validated resets, observations, phase rewards, training CLI, playback and tests. Rebuild complete native demonstration windows with fingers, velocities and grip events. Test staggered resets, false captures, deliberate release, ground contact, timeout and stale state. Fix reproducible bugs with regression coverage.
5. Profile the physical baseline, then benchmark the compact actor and critic and high-impact rollout optimizations in the notes. Aim for at least 2× throughput or time-to-quality improvement at comparable performance. Avoid spending time on marginal improvements. Report actual measurements and unsuccessful experiments.
6. Train and compare random-only, demonstration-mixed and error-prioritized policies. Preserve broad randomness and keep support failures separate from tracking errors. Use fresh PPO rollouts. Evaluate on fixed held-out cases and an uninterrupted right foot, left foot, right hand, left hand ascent with two seconds of final hold. Distinguish recorded replay, scripted grip tests and learned-policy success.

## Execution and reporting

Use independent subagents only where authorized and useful, with separate file ownership and one integration lead. Keep the three batches focused on model and replay, physical control and poses, then performance and training. Minimize duplicate exploration. Tackle remaining independent work if a dependency is blocked. Do not silently substitute a different ladder, weaken validation or launch paid external compute without authorization.

After each milestone record changed files, exact commands, measurements, failures and artifact locations in a concise progress log. Check off only verified items. If GPU access, dependencies or budget prevent full runs, complete feasible local tests and provide reproducible launch commands and the exact remaining work. Finish with a summary of what works, what is unverified and the next actionable step. Keep the repository runnable and preserve user changes.
