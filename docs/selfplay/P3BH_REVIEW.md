# P3BH independent learner integration review

2026-10-25. Scope: the sealed P3BH package, the three-team runtime/admission integration, and the reused P3AQ–P3AS learner components. See the sealed independent acceptance and verification package under `tmp/p3bh-independent-review-01/` for the final machine-readable result.

## Decision

No blocking source-code findings were identified for the exact bounded pilot. The acceptance is limited to 144 unique training games, its second-round recovery replay, and 144 native/reference evaluation executions at the canonical output `tmp/selfplay-p3bi-learner-pilot-01`. It does not authorize learner scaling or another team admission. The command remains responsible for enforcing the pinned environment, source and one-attempt output checks.

The next delivery should **execute and audit the entire pilot**, including optimization, nonempty-optimizer recovery and both evaluation baselines. No additional preparation-only review is needed between these already reviewed stages. The pilot was not launched during this review; no trained production checkpoint or strength result is claimed.

## Evidence and code reviewed

- All **245 targeted tests passed independently**, with zero failures/skips, in 248.66 seconds of pytest time and 250.27 seconds of guarded outer time. These include actual CPU/CUDA PPO unit integrations, checkpoint recovery, coordinate invariance, corrupted input rejection and three-team authority checks. Unit-test models are disposable; these updates are not the prepared production pilot.
- The release bindings and manifests were checked, and the production plan loader verified all **327 current sources**, including all **320 unchanged accepted runtime sources**. The 216 planned contexts are reproducible and seed/identity-disjoint across training, diagnostic, calibration and evaluation partitions. The existing admission reader recognizes the exact three teams.
- The independent artifact-audit receipt recomputes the saved **126 diagnostic executions / 1,805 boundaries**, behavior probabilities and values, same-player GAE, coordinates, reference equality and saved recovery evidence. It adds no battle executions. The separate full synthetic audit reloads each initial/final model and checks all five tasks, probability gains, greedy choices and held-out coordinate probabilities without optimizer updates. Final audit results and durable command exits are prerequisites for the acceptance receipt.
- Source inspection covered actor-only encoding, conditional joint actions, ordered preview, coordinate pullbacks, complete-game collection, same-player terminal returns, global advantage normalization, weighted microbatch accumulation, clipped PPO, KL stopping, parameter checks, optimizer/RNG checkpointing, live-session replay, evaluation accounting, source guards and the exact review reader. The pending template remains non-authoritative.

The independent review uses a guarded process for tests and each audit, recording invocation, output, actual exit, sampled process-tree CPU/RSS and power-hold release. It does not reinterpret the earlier unexplained 7h28m interval as compute time or assign an unsupported cause. The current test run completed normally; that does not explain the historical interval.

## Limits that matter for the next decision

**This is a functional learner, not yet evidence of competitive learning.** Two 72-game rounds yield at most four optimizer steps. Each epoch accumulates the whole rollout's microbatch gradients before one AdamW step. Increasing rollout size alone therefore does not proportionally increase the number of optimization steps. The next larger experiment must deliberately specify rollout size, update frequency and sample reuse.

**The evaluation is small and restricted.** There are 36 unique contexts per baseline, reused between native and reference execution. The 144 backend evaluations are not 144 independent statistical samples. Report wins/losses/draws without treating this as broad strength, and do not count the 72-game recovery replay as new training data. The diagnostic's 126 executions similarly include replay and device/batch comparisons.

**CUDA helps a measured component.** The sealed 5.39x figure compares matched 16-actor gradient workloads. It is not end-to-end throughput. The reported collection measurements remain about 2.5–2.8 games/s, and the round projections exclude important overhead. This review verifies the benchmark's sealed evidence, but does not rerun or independently claim its timing ratio. Measure total pilot wall time before choosing a larger budget.

**Three admitted teams remain the principal diversity limitation.** The five synthetic tasks verify learnability of explicit toy objectives and coordinate invariance; they do not demonstrate battle strategy or held-out team generalization. The current 509,602-parameter model is a smoke architecture. Neither current model size nor a larger network alone reproduces the author's system.

The prepared pilot's internal wall checks are phase-boundary checks; optimizer work can run between checks. Run it under the reviewed process-tree outer guard as well, recording startup/audit time separately. A failed canonical attempt is evidence to diagnose, not a directory to delete and retry silently.

## Accepted handoff and larger milestones

The normative follow-on plan is [EXECUTION_ROADMAP.md](EXECUTION_ROADMAP.md). It replaces the sequence of preparation-only milestones with:

1. An executed and audited learner pilot, recovery and transfer evaluation in one delivery.
2. A multi-seed learning experiment controller plus cohort-level diversity support and one exact larger-run proposal. The suggested planning budget is three seeds × 4,096 training games, with separate holdout evaluation; this is **not** granted by the current bounded acceptance. Target 24–64 teams across 8–16 families where feasible, or assess a separately reviewed reference-training route if native coverage is delaying useful learning evidence.
3. A diverse-team strength result against stronger frozen opponents, followed by a matched policy-only/search evaluation with an explicit latency budget.

Use complete milestone outcomes and one consolidated review. Routine fixes, relevant regressions, profiling and artifact sealing belong within the work package. Preserve meaningful runtime/admission, learning-contract and compute-budget boundaries; do not turn every internal substep into a new user checkpoint.

Exact accepted inputs:

- Plan: `tmp/selfplay-p3bh-learner-plan-04/run-manifest.json`, SHA256 `49964b6f960a41b2a956f0254be2aa021e75cbe416be6cf86cec1369386c09dd`.
- Diagnostic: `tmp/selfplay-p3bh-learner-diagnostic-03/run-manifest.json`, SHA256 `1b8e0659e61e7a277b6123bad1c1eddca44c0da3e3b2b007fcd6e28757c8d2ea`.
- Admission: `tmp/selfplay-p3bh-admission-01/run-manifest.json`, SHA256 `90b574fc52434cd663b1bba62c113e43ee734178f697c9b0657ede30493e11bf`.
- Source digest: `7188a2bc1e9b3cad6f4baaab93e44d0f661aed37411390a6dd3c5a7828cacfac`.
- Independent acceptance: `tmp/p3bh-independent-review-01/acceptance/run-manifest.json`; use the full file SHA256 recorded in `tmp/p3bh-independent-review-01/review/run-manifest.json` and `pilot-command.json` there.

No production source, historical report, old admission or sealed campaign is changed by this review. Handoff/continuation receive an additive update, with their prior bytes retained in the independent review package. Three teams remain admitted; strength remains unmeasured.
