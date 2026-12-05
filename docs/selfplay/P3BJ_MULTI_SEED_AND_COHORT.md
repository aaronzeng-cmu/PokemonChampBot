# P3BJ: multi-seed learning controller and 32-family reference route

Completed 2026-10-25T20:43:40.699020-04:00. This implemented and executed package is ready for one integrated review. No larger experiment or new admission occurred. The accepted native runtime, old learner executable, helpers/live behavior, corpus seals and regulation switch remain unchanged. Admission is three teams; strength remains unmeasured.

## Executed validation

- 91 final new tests passed in 141.73 seconds, plus 73 adjacent collector/PPO/checkpoint/coordinate regressions in 29.69 seconds: 164 distinct targeted tests.
- 276 complete backend executions, 3,715 boundaries and 6,565 actor decisions passed the passive artifact audit. Breakdown: 72 native population-arm plays, 36 recovery replays, eight native/reference parity plays, 128 reference cohort uniform/codec games and 32 reference cohort neural games.
- These executions represent 200 unique constructor contexts. Paired arms, repeated backends and recovery are not additional independent samples.
- Stored role versions, legal choices, both sides' behavior probabilities/values, learner-only GAE and per-player RNG consumption reproduce. Native/reference semantic trajectories match. Maximum stored native log-probability re-evaluation error was 9.54e-7.
- Fresh-process live recovery with nonempty AdamW reproduces all 36 trajectory file hashes, population versions, optimizer/global/player RNG targets, and 12 committed prefix boundaries exactly.
- One explicit synthetic parameter-norm fixture initialized AdamW. There were zero battle PPO steps, zero new training credit and zero new admissions. The passive audit ran no new battles or optimizer steps.

The actual diagnostic outer duration was 183.85 seconds; passive audit was 68.47 seconds. Both have durable integer-zero exits, no surviving descendants or cleanup, and successful power release. Combined execution plus audit was 252.32 seconds; development, tests and preparation are separate.

Sampled tree RSS peaked at 4,366,106,624 bytes for execution and 3,772,248,064 for audit. Observed lifetime CPU lower bounds were 180.98 and 67.06 seconds. Parent CUDA allocator peaks were 139,023,360 allocated / 312,475,648 reserved bytes; driver, desktop and other-process memory are outside those numbers.

## Implemented learning path

The new config is config/selfplay/learning_experiment.json; CLI is scripts/selfplay_learning_experiment.py.

experiment_design.py freezes schedules, source closure, budgets and one canonical run/output/global claim. Pending, wrong-source, wrong-budget, wrong-domain and copied-output acceptances reject. Worker ownership binds the original host PID and creation time. experiment_host.py captures actual outer and worker exits, monitors limits, releases power, includes final artifact audit, and seals success only after all execution floors pass. Windows progress sharing errors remain advisory and cannot orphan a child or bypass a limit.

experiment_population.py batches actor-only inference across independently versioned sides. Exactly one learner role per game enters PPO in both arms. Frozen opponent samples never enter the loss or advantage normalization; both raw streams remain auditable. The transactional clock, complete-game requirement, legal candidates and terminal-only zero-sum rewards follow the unchanged foundation. On collection failure it preserves every committed prefix and completed/censored game, without replacement.

experiment_checkpoint.py saves the whole population, AdamW, global RNG, per-player RNG and live sessions. learning_experiment.py implements all seed/arm runs, per-run fresh-process recovery, fixed checkpoint evaluation, final holdout, small learned native/reference parity and a read-only artifact audit. Self-review repaired the startup order so deterministic settings are initialized before checking the reviewed runtime fingerprint.

experiment_evaluation.py pairs context outcomes and resamples independent training-seed clusters. Actions, boundaries, baselines, backends and recovery do not inflate sample counts. Architecture, hyperparameters, population weights and criteria are project experimental defaults, not disclosed mikumiku37 settings. Neither the search foundation nor these diagnostics constitute a performance replication.

## Batch diversity route

The frozen cohort selects 32 teams from 32 new training families. The source corpus has 1,250 training teams / 969 families; family assignments were preserved without loading held-out team sets. Selected coverage is 22 species, 78 moves, 21 abilities and 20 items. Greedy selection favors shared missing-mechanic reuse and low marginal native work. Its 168 additional conservative requirements are an engineering worklist, not native semantic support.

All source/runtime/team/family hashes and spread provenance are retained. There are 366 source-level spread annotations marked known across potentially multiple sources; this is not 366 distinct creatures or a claim of author confirmation. No new spreads were reconstructed or imputed.

reference_cohort.py supplies a separate reference-only scope, adapter and independent admission reader. It cannot widen a native certificate. Its training reset rejects before separate reference admission; the actual diagnostic verifies rejection. The same collector, candidate law, reward/completeness contract and learner packing execute through this adapter. The larger experiment proposed here remains restricted to the current three native teams.

Every selected team passed actual reference neural inference in CTS and OTS. The 128 uniform/codec games span both mode/learner-side combinations and produced 1,750 boundaries / 3,084 decision actors. The 32 neural games produced 498 boundaries and reproduced stored behavior. Maximum context was 109 chunks, below the existing 1,024 bound.

Reference neural collection was 32 games in 11.551 seconds: 2.770 games/second. Uniform plus codec and incremental storage was 128 in 48.896 seconds: 2.618 games/second. The native and cohort workloads differ; no cross-domain speed ratio is claimed. This is broad adapter/model integration coverage, not an exhaustive public-observer future-state proof or admission certificate.

## Exact larger experiment, unlaunched

Proposal: tmp/selfplay-p3bj-experiment-proposal-05/run-manifest.json
SHA256: 73030290204fd1186f80e21a9629306f853548f8f0223a3160c5679b75d6977d
Source digest: 32b9d4f45a5aa915e3e1b542bcf5affca8ec5138cf652e44b07350b08f1cedf7
There are 340 bound execution/validator/CLI/test sources and source copies. All 327 accepted execution files plus the three additional P3BI auditor files are preserved.

- Three independent seeds, two paired arms and 4,096 complete games per arm/seed: 24,576 primary training games.
- 64 games per rollout; one learner role per game; full-rollout weighted gradient accumulation; microbatch 16; two epochs. Maximum 128 primary AdamW steps per arm/seed, 768 total. The unchanged KL guard can stop an epoch; actual steps and sample reuse must be recorded.
- Latest arm: detached current-policy opponent. Population arm: uniform 25%, from-scratch initial 25%, immediately preceding rollout policy 50%; initial is the first previous snapshot. Actual allocations and versions are recorded. The two arms share initialization/context seeds; neither imports the P3BI trained checkpoint.
- Development checkpoints at 1,024 / 2,048 / 4,096 games, using 144 development contexts per baseline and seed. Highest development score against initial selects an exploratory checkpoint, with earliest-checkpoint tie break.
- Prespecified primary is the fixed final checkpoint. Its holdout uses 576 unique contexts per baseline per training seed: 16 in each of 36 team-pair/mode/learner-side strata. Baselines share paired contexts. Train, development, holdout and parity seeds are disjoint.
- Primary gain: final score against frozen initial minus 0.5. Minimum useful gain is 0.05. Resample contexts within seed, then independent seed clusters, with 10,000 bootstrap draws / 95% percentile interval. Three clusters still limit uncertainty calibration. Negative or inconclusive is a valid outcome; no extension, exclusion or pooling.
- 12,096 evaluation games, 384 recovery replays and 48 native/reference parity executions. Total: 37,104 backend executions. Recovery adds no learning credit.
- Canonical ID: c00dca47195b425c997c8812be1665d9. Output: C:\Projects\Fun\PokemonChampBot\tmp\selfplay-learning-runs\c00dca47195b425c997c8812be1665d9. Global claim: C:\Projects\Fun\PokemonChampBot\tmp\selfplay-learning-runs\c00dca47195b425c997c8812be1665d9.claim.json. Both remain absent. Production authority rejects the sealed pending template before creating either.

A changed learning contract and larger compute budget require integrated independent review and explicit exact-budget launch authorization under EXECUTION_ROADMAP.md. The pending template is not approval. The bound helper tmp/p3bj-launch-reviewed.py accepts only the future review path/hash, fixes all other arguments and rechecks authority. proposed-command.json records all run pins.

After acceptance, refresh RAM/GPU/process/disk checks and announce the concrete start/finish window. Complete all six runs, recovery, evaluation and audit together before the next result review.

## Cost and acceleration

Native latest collection was 36 games / 443 boundaries in 9.824 seconds: 3.664 games/second, excluding storage and packing. Population collection was 36 / 454 in 11.514 seconds including its live checkpoint; this composite is not a clean speedup comparison. Across 72 games, serialization took 7.891 seconds and learner-only packing 3.889 seconds. Behavior rechecks are separate.

Latest coordinate conversion took 2.806 seconds, encoding 0.558, inference/collation/sampling 1.639. Together these are about 51% of collection; the balance includes simulator export/steps, reset guards and collector bookkeeping. Population fragmentation produces smaller frozen-policy batches. CUDA already accelerates neural work; it cannot directly accelerate simulator execution, coordinate JSON conversion or provenance I/O. Isolated gradient speed is not whole-pipeline speed.

Full passive behavior/GAE/RNG audit took 13.190 seconds for 72 core games. Combining new stage rates with P3BI measured update seconds per learner sample gives a linear estimate of 6.89 hours. Plan provisionally for 7–11 hours end to end, not a guarantee. Policy changes can lengthen games.

Proposed limits: 12-hour monitored host wall, 120-second outer allowance, 24-hour observed CPU budget, 8 GiB sampled tree RSS, 4 GiB per-process CUDA allocator budget and 12 GiB output checked every 60 seconds. CPU is a sampled lower bound; RSS/storage can observe a transient after it occurs. The storage check includes audit output; allocator accounting excludes display/driver memory. No long experiment was launched.

Next speed targets are CPU coordinate/context conversion and episode serialization, then persistent-worker/native-export cost. More GPU capacity alone addresses a small fraction of the pipeline. Require preserved fixed trajectories/returns and an end-to-end gain before changing this freeze.

## Self-review and continuation

This is a self-reviewed package, not independent acceptance. Tests cover canonical/reused identities, host birth, acceptance pins, wrong domains/budgets, Windows progress sharing, real exit/failure bookkeeping, limit violations, power release, censor-evidence capture, both raw streams, learner masks, expanded GAE, synthetic PPO/checkpoint recovery, runtime initialization and holdout/checkpoint leakage.

Early evidence remains intact. tests01 had 70 passes/two import-cache failures because code was edited during that invocation. tests02 lost its child exit after the progress recorder hit a Windows sharing error; it is not credited as a pass, and an outside-sandbox check found its specific PID absent. controls04 had 13 passes/two missing synthetic fixture-file failures. Guard and fixtures were repaired; final 91 plus adjacent 73 passed. Superseded unapproved proposals 01–04 remain preserved. No failed campaign sample was retried, excluded or pooled.

Next major delivery after acceptance is the complete six-run learning experiment and its learning verdict. The 32-family reference route separately requires scope/admission review before diverse training; the native certificate cannot cover it. Actual admission remains three, strength unmeasured. No paid compute, public ladder, deployment, emulator input or messages to others were used.
