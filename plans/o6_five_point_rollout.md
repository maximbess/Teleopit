# G6 climbing controller — priority checklist

**One target scene.** Use the coworker's eight-rung G6 ladder and physical O6 hands for training, pose generation and evaluation. Keep the existing five weighted points and add one OPEN/GRIP request per hand. The old 14-rung setup supplies pose intent and a checkpoint for comparison only.

**First milestone.** From a reproducible G6 stance, release one hand, clear the rung, regrasp and load it while the other hand holds. Repeat on both sides without welds or external support.

See the [verification log](g6_progress.md). Continuous replay fails physical transfer checks on this host. Controller integration is CPU-only.

The original ladder launch commands now use G6. See [launch checks and simulator discrepancies](g6_progress.md#g6-launch-migration) before scaling. The CPU and Warp classifiers agree on identical contacts, but the simulators produce different digit contacts for some poses.

## Do in order

- [x] **Verify the scene and inventory.** Confirm the archived G6 geometry and create [candidate G6 rung assignments for all 55 legacy poses](o6_pose_inventory.csv). 23 static snapshots passed the [nominal controller reset check](g6_reset_audit.csv). 32 intents remain rejected.
- [ ] **1. Reproduce the reference.** Pin the coworker's model, ladder, actuators and simulation settings. Replay the complete ascent. Fix the five-point benchmark and record baseline timing and contact outcomes.
- [x] **2. Prove physical grip on one stance.** Start from the native demonstration stance. Fit the two hand profiles. Test opening, clearance, capture, load transfer and release separately for each hand.
- [x] **3. Repair five representative poses.** Port the existing fit-and-retry loop. Validate the seed, crossed arms, one free hand, one lifted foot and a both-hands-free pose. Inspect each in simulation before bulk conversion.
- [x] **4. Migrate the remaining 50 intents.** Run the same loop, repair failures, and record each outcome. Admit only verified static resets and validated transition windows to the appropriate pools.
- [ ] **5. Integrate the controller.** Connect five targets, grip requests, measured hand state, rewards and partial resets. Verify that a requested opening is allowed and a failed grasp cannot score as success.
- [ ] **6. Benchmark before scaling.** Compare full and compact networks on G6. Profile rollout and learning together. Pursue changes that materially reduce time to the same quality.
- [ ] **7. Train and evaluate.** Mix broad randomness, native demonstration windows and difficult cases. Finish with both foot transfers, both hand transfers and a two-second hold without a reset.

[Implementation and testing notes](five_point_sampling.md) · [Pose migration inventory](o6_pose_inventory.csv)

## Out of scope for this pass

No multi-ladder training, hybrid rung geometry, new welded-hand training or full-scale PPO before the physical reset and grip tests pass. Keep the legacy assets intact for reproducibility.
