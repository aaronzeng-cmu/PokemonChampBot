# Next milestone: diverse learning with a stronger internal evaluation

2026-10-27. Continuation of the outcome-based roadmap after P3BM. This is a work-package plan, not a launch approval or team-admission receipt. The historical `EXECUTION_ROADMAP.md` and accepted three-team executables remain unchanged.

## Outcome to deliver

Deliver one working diverse-team learner and a reproducible internal strength measurement: reference-cohort integration, independent admission evidence, frozen opponents and family splits, a bounded multi-seed learning experiment, recovery, final evaluation, complete audit and one consolidated report. Negative or inconclusive results are valid outcomes. Do not repeat the three-team latest-versus-population experiment solely to narrow its small arm difference.

P3BM establishes restricted-domain learning. Its frozen-initial/uniform opponents are now close to saturation. Its three training seeds and three teams cannot establish broad strategy, unseen-family generalization or ladder strength. Retain all six final policies as historical opponents and transfer baselines. Use latest self-play as the simpler provisional engineering default; this is not a statistical claim that latest is stronger. Preserve the population implementation for later, targeted comparisons.

## 1. Admit and integrate diversity as a batch

Use the already prepared 32 new training families as the first reference-only cohort. Identify its exact sealed proposal and source bindings from the accepted diagnostic lineage; do not treat a historical proposal with obsolete source bindings as current authority. Preserve provenance and known/assumed-spread annotations. Count families as well as teams; the selected cohort covers 22 species and is biased toward shared, inexpensive mechanics, so it is not a representative sample of the whole metagame.

Implement a versioned configurable pool rather than widening the frozen `ThreeTeamTrainingPool` contract. Keep native admission (three teams) separate from reference-only training admission. Original teams may be retained as an explicitly weighted anchor stratum, but broad-cohort sampling must not be dominated by them. Sample families uniformly initially, with explicit variant and ordered-team-pair rules. Report actual exposure by family, mode, side and opponent.

The cohort-level acceptance package should cover every selected team in both information modes and both player roles, using balanced cross-family pairings. Add focused interaction cases for requirements not exercised by those games. A 32-team diagnostic need not exhaust every ordered pair, but must state untested interactions and must not call sampled coverage exhaustive.

Required checks are legal preview and joint-action conversion, forced replacement, public state and actor information boundaries, complete rewards and termination, behavior probability reproduction, learner-only returns, fresh-process recovery with nonempty optimizer state, and bounded trajectory retention. Include adversarial hidden-state changes that must not alter a CTS actor until the information is revealed. Verify OTS disclosures separately; access to a complete simulator state must not turn into privileged policy input. These are adapter/learner checks against the reference backend, not a claim that the native engine supports the cohort's additional mechanics.

Allow independent review to decide the whole reference cohort in one decision after these checks. Native mechanics expansion should target shared requirements with measured value and proceed alongside the reference route. Do not require completion of all 168 additional conservative native requirements before learning on the reference cohort.

## 2. Freeze meaningful evaluation before training

Preserve the corpus's existing family split. The 32 selected families are all training families: holding out random variants, battle seeds or opponents from those families does not create a family-generalization test. Build separately authorized evaluation-only adapters for development and final-test families; never feed those teams into optimization. A practical first target is at least eight development and sixteen final-test families, subject to actual eligible yield. Freeze the final set using metadata/rules before inspecting performance; disclose exclusions and do not replace difficult teams after observing losses.

Use two distinct evaluation distributions: new battle contexts on training families, and entirely held-out families. Balance team ownership and battle side; stratify CTS and OTS. Pair models/opponents on the same contexts while retaining independent RNG streams and explicit action-selection rules. Preserve score (win=1, draw=0.5, loss=0), win/loss/draw counts and incomplete-game accounting separately. Cutoffs are not silent draws or replacement opportunities.

Freeze a small stronger opponent suite:

- All six P3BM final checkpoints, with an explicit uniform ensemble-selection rule. Do not choose a particularly weak seed or arm after inspecting new results.
- A deterministic reproducible joint-action heuristic using only the allowed actor view, accounting for targeting, type effectiveness, immunities, switching and common protection interactions. Treat its strength as unmeasured until calibrated against P3BM.
- An existing project checkpoint or project bot where its action/information contract can be adapted faithfully. Candidate code exists in `src/doubles/rl/policy_registry.py` and `src/doubles/rl/league_opponents.py`; inspect compatibility first. Label a fallback heuristic by its actual implementation, never as the original bot.

No paid inference or external service is needed for this baseline suite. Uniform and frozen initial remain cheap sanity checks, not the new primary success metric. Run a small cross-play matrix among the frozen opponents to expose trivial or broken baselines. Avoid opponent-suite changes based on final holdout results.

First measure P3BM zero-shot transfer on development families and freeze the baseline evaluation contract. Confirm vocabulary/feature/checkpoint compatibility before claiming zero-shot transfer: resizing embeddings or adding new learned inputs changes the model. Retain the original representation when compatible; otherwise label the transfer limitation explicitly and make any migration a separate recorded treatment. Execute the final holdout once under the frozen endpoint contract, including frozen baseline checkpoints, so there is no repeated test-set tuning.

## 3. Run one bounded diverse-learning experiment

Reuse the proven complete-game collector, single-learner-side loss, 64-game rollout, two accumulated full-rollout PPO steps, bounded 64-game evaluation storage, deterministic checkpointing and update audits unless a measured defect justifies a change. Keep the model architecture fixed for the first diversity experiment. Changing diversity, architecture, update frequency, sampling and search simultaneously would make its result difficult to interpret.

Default treatment: continue each of the three latest-arm P3BM checkpoints on the broader training distribution, with exact optimizer/RNG ancestry and a declared opponent rule. Compare each resulting policy against its own frozen predecessor as a paired transfer/improvement baseline, plus the fixed stronger suite. This measures incremental diverse training, not from-scratch replication. If a from-scratch treatment is necessary to test a concrete transfer concern, include it explicitly with a matched budget; do not silently pool it with continuations.

Planning starting point: three seeds with 4,096 additional complete games per seed (12,288 primary games, at most 384 primary optimizer steps under the unchanged two-step/64-game contract). This is a calibration target, not permission to launch or an assertion of sufficient learning. Use the integrated reference rollout/update/evaluation/audit path to select the final affordable game and evaluation budget once, before freezing the run. Do not double it automatically merely because P3BM was successful.

Predeclare the fixed final checkpoint as primary. Use development results only for implementation choices and exploratory checkpoint comparisons. Recommended primary endpoint: final policy score against its own frozen P3BM predecessor on held-out families, with symmetric team/side allocation, measured above 0.5. A five-percentage-point useful gain is a reasonable planning target, not a retroactive gate. Freeze the exact endpoint and threshold before launch. Scores against the complete P3BM ensemble and stronger heuristic/project opponents are prespecified secondary checks against narrow predecessor exploitation. Report absolute scores and family transfer separately; winning the primary comparison while losing badly to the stronger suite establishes incremental learning, not strong internal play. Preserve a valid negative/inconclusive result without emergency extensions.

Uncertainty must account for independent training seeds, paired contexts and family reuse. Use family-level resampling or family-level summaries in addition to seed clustering; many games involving the same few families are not independent generalization evidence. With only three seeds, retain per-seed results and explicit uncertainty limitations. CTS/OTS and opponent-specific scores are planned diagnostics unless declared as co-primary beforehand. Avoid choosing an apparent winner from many post-hoc comparisons.

The exact proposal must enumerate training, calibration, development, holdout, recovery and parity executions separately, optimizer-step limits, sources, family splits, opponents, checkpoint ancestry, cutoff policy and wall/CPU/RAM/GPU/storage limits. Include realistic audit and startup cost. Use a fresh canonical run and one-use launch authority; P3BM's consumed claim cannot be reused.

## 4. Make speed work part of this delivery

Profile the actual larger reference workload, including reset, actor encoding/canonicalization, candidate packing, inference, simulator step, compression/storage, update, source checks and passive audit. Measure from outer process start through audited completion. The earlier reference-cohort 2.77 games/s measurement is a diagnostic workload, not a forecast for the complete new campaign; the native and reference workloads were different.

P3BM's recorded training components total about 2.11 hours collection, 0.84 hours serialization, 0.42 hours packing and 0.35 hours optimizer work. Evaluation timers total about 1.15 hours. The execution timer is 5.12 hours versus 7.81 hours for the captured command. The roughly 2.69-hour difference includes audit and wrapper/startup work; it is not a separately measured pure-audit duration. Optimizer work accounts for only about 4.5% of that complete wall time: faster gradients alone cannot remove most of the delay. These component timers are nonexhaustive and should be improved as part of the next implementation.

Prioritize persistent simulator workers, inference across active games, reusable typed actor representations and eliminating duplicate serialization/decoding if the new profile supports them. Keep storage/audit batches bounded. Cache immutable source/artifact verification only within an explicit verified scope, invalidating it on changes; do not remove checks at admission, checkpoint, launch or finalization boundaries.

Consider auditing immutable completed rollout artifacts incrementally to reduce the final serial tail, with bounded queues and atomic completion records. Measure contention first: overlapping audit and simulation can slow the run or increase peak memory. Preserve exactly the same audit result and recovery guarantees. Full intermediate optimizer replay is not required everywhere merely to optimize the audit; current boundary checks and designated exact recovery remain distinct evidence.

Judge an optimization by total time to the audited result at matched work, not isolated GPU speed or collection throughput. Bundle useful changes into the cohort implementation; do not make a microbenchmark or source reseal its own planned milestone. Keep power holds, durable process-tree exits and observed resource limits.

## Delivery and review boundaries

The implementation delivery includes the executable cohort path, all relevant regressions, bounded real cohort/learner/recovery diagnostics, frozen evaluation suite, measured budget and one exact campaign proposal. Resolve routine implementation failures inside that package. One integrated independent review can cover the new reference admission and learner/evaluation contract together. Obtain one explicit compute approval for the final bounded campaign; a plan is not that approval.

After approval, execute all seeds, recovery, development, final evaluation and audit without another routine permission stop between stages. Deliver the result, failure analysis if applicable and a decision on the next bottleneck. Preserve failed canonical attempts rather than relaunching them as retries.

If diverse policy learning improves against meaningful opponents, the following milestone should bundle policy-only strength measurement with a latency-matched search ablation using the same checkpoint, opponents and contexts. Add model capacity, static dex features or a richer opponent league only when observed failures motivate a controlled comparison. Ladder testing and live deployment remain separate scope decisions. Neither P3BM nor the proposed internal experiment alone reproduces the author's competitive performance.
