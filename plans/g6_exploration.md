# G6 movement exploration

## G6.6 advantage-based sampling

Use `--g6_6` to replay an existing checkpoint bank offline. Add `--g6_3` for local discovery or `--g6_5` for DeepSeek and local discovery. G6.6 enables replay by itself. With an empty bank, the ordinary reset distribution runs until discovery supplies entries. Pass the flags again on resume.

```bash
python train_mimic/scripts/train_ladder.py --gpu_ids 0 --num_envs 4096 \
  --resume "${CHECKPOINT:?Set CHECKPOINT to the G6 model path}" --max_iterations 50000 \
  --g6_5 --g6_6
```

By default, 30% of resets draw a bank command. Change this with `--bank_fraction`. Each command has two checkpointed scores in original and mirrored order. After each PPO rollout, each observed score moves 10% toward the mean absolute raw GAE for its transitions across all ranks. Raw GAE is the stored return minus the rollout value estimate. Invalid simulator steps are excluded from scoring. The five targets, rewards, PPO minibatches and loss are unchanged.

Within the bank, 95% of draws use scores weighted by the configured orientation probabilities. The remaining 5% use uniform rows and the original orientation probabilities. New entries start at the bank mean. Legacy banks start uniform and use the first observed batch mean to initialize the scale. Near duplicates retain the existing command and scores. Above 512 rows, the higher of each row's two scores determines retention. TensorBoard reports `G6/bank/mean_priority` and `G6/bank/max_priority`. High absolute advantages can reflect critic error or noise. Evaluate left and right tracking independently.

DeepSeek can choose any default start, including transitional poses, without per-pose quotas. It gets support rungs and validation duration and proposes plausible single-point commands or holds. The worker seeks `--probe_count` distinct valid agent requests per cycle. It keeps requested targets even on falls or poor tracking, records diagnostic failures under `trial_issue` or `fell`, and skips invalid simulations. Acceptance does not certify reachability. Local probes use fresh bounded displacements from default starts to avoid accumulating unverified offsets.

## G6.3–6.5 without G6.6

Resume the current five-point PPO controller on the GPU server from the repository root.
Set `CHECKPOINT` to the server's model path first.

```bash
python train_mimic/scripts/train_ladder.py --gpu_ids 0 --num_envs 4096 \
  --resume "${CHECKPOINT:?Set CHECKPOINT to the G6 model path}" --max_iterations 50000 \
  --g6_3 --g6_4 --g6_5
```

All three features default to off. Keep the same flags on resume.

* `--g6_3` runs local CPU movement discovery at launch and every 500 additional updates. Set `--probe_interval` to change this. Only one worker runs per job. Busy intervals are skipped and outstanding probes are cancelled on exit.
* `--g6_4` uses bank targets on 30% of episode resets once entries exist. Adjust with `--bank_fraction`. The remaining resets follow the existing distribution, including G6.2 if enabled. Alone this flag replays a checkpoint bank without new tests.
* `--g6_5` asks DeepSeek V4 Pro (thinking enabled, `reasoning_effort=max`) for movements until the current snapshot has exposed 30 distinct weak spots. Set `--probe_count` to change this goal. Offline discovery uses the same flag as a fixed local test count. The agent requests batches of up to 30 and sees the latest 50 results. By default `--probe_max_rounds 6` bounds API calls per cycle. Each request allows 32,768 output tokens including reasoning, with a 300-second socket timeout. The worker watchdog allows 15 minutes for simulation plus 5 minutes per configured API round. The worker stops early on API failure and retains partial results. A separate local exploration pass and matched controls do not count toward the goal. Run G6.3 and G6.4 alone to stay offline.

For the same starting pose and moving point, displacements within 2.5 cm of a tested command are skipped. A weak spot is a fall, failed stability/support/progress check, error or drift over 5 cm, jitter of at least 1 cm, or a final-second joint range of at least 5 degrees. Invalid simulations and easy holds do not count. The numbered JSON records `hard_count`, `hard_target`, `agent_calls` and `stop`. Each result records `hard` separately from `accepted`. Only hard agent movements that pass replay checks can contribute targets. Local probes can still add successful exploration seeds.

The worker uses DEEPSEEK_API_KEY from the environment or repository-root .env. It sends pose coordinates, movable indices and the prior round's compact results. DeepSeek gets a share of the test budget for each starting pose and selects one named point per command, or a hold. The worker validates the relative displacement in centimeters, derives labels from the actual directions and skips duplicate commands within a pose. Foot probes require a latched hand. Local discovery can still extend a bank entry to a multi-point target. The next request includes the requested and achieved motion of the commanded points, error, jitter, joint span, drift and rejection reasons. Invalid responses and network errors fall back to local proposals. No API key is required for offline discovery.

## Reading results

Look in the run's `exploration/` directory. Numbered JSON files record each snapshot's proposals, outcomes and replay candidates. Each numbered JSON file includes `api_usage` with the model and provider-reported token counts per response. TensorBoard logs `G6/bank/prompt_tokens`, `completion_tokens`, `reasoning_tokens` (included in completion tokens) and `total_tokens` per cycle when all calls report usage. Numbered logs include worker failures and API fallback notices. `bank.json` reflects the last merge. Checkpoints include the bank, sampling counts and previous results. TensorBoard reports `G6/bank/size`, `draws`, `accepted`, `hard_found`, `agent_calls` and `agent_tests`. Draws are cumulative per rank for this run. Accepted counts precede deduplication.

Each nominal CPU trial lasts three seconds. The final second measures mean tracking error, maximum inactive-point drift, jitter around the mean and peak joint range. A reach must make at least 1.5 cm of projected progress on a requested point. Failed reaches with over 5 cm of drift trigger a matched hold test. Only difficult holds are replayed. Ground hits, invalid states, unsupported endings, large oscillations and persistent self-collisions are filtered.

The bank stores the reached coordinates for moving points and preserves the verified starting targets elsewhere. Further proposals can extend those coordinates from the same verified reset. This avoids starting PPO from untested dynamic states. Replay mirrors left and right, favors difficult and less sampled entries and caps the bank at 512. The measurements indicate nominal reachability and do not certify performance under randomized training physics.

## DeepSeek startup check

With `--g6_5`, rank zero makes one small authenticated Pro request before trainer setup. This check uses JSON mode with thinking disabled and a 15-second socket timeout. Discovery still uses maximum reasoning. Look for `G6 DeepSeek OK` or `G6 DeepSeek FAILED` in the console and `deepseek_startup.json` in the run folder. The check is separate from the discovery call budget. Failure leaves training enabled and the discovery worker retries with local fallback. Without `--g6_5`, startup prints `G6 DeepSeek OFF` and makes no check.
