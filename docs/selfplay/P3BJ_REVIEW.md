# P3BJ integrated independent review

2026-10-26. **Changes required before the long experiment.** The controller and cohort work constitute a substantial milestone, but the proposed launch should not consume its one-use claim until the two findings below are resolved together. This review does not authorize the long run or reference-cohort admission.

## Findings

### P2 — The long-run auditor can accept invalid update evidence

`src/doubles/selfplay/learning_experiment.py:274–291` checks counts, finite values, checkpoint hashes and optimizer step bookkeeping, but does not establish that an update changed learner parameters or reproduce the reported learning summaries. In contrast, the existing `three_team_pilot_audit.learning_check` checks parameter change, advantage statistics, entropy, initial value MSE, final KL/value MSE and the KL-stop result.

Two independent review controls exercised the actual training-rollout audit with saved P3BI actors/checkpoints and controlled checkpoint-schema adaptation. Evaluation/statistics and proposal plumbing were stubbed because these controls isolate the training audit. Both incorrectly produced a sealed `passed: true` result:

- The pre/post learner parameters were identical while the fixture retained nonempty AdamW state and recorded optimizer steps.
- `advantage_mean`, final `post_update_approximate_kl` and final `post_update_value_mse` were changed to `12345.0`.

These are auditor rejection failures, **not evidence that the actual PPO updater performed either bad update**. The updater itself checks parameter changes, and the existing unit tests pass. Nevertheless, the independent final audit is supposed to catch incorrect update records; accepting these mutations weakens the evidence for a 7–11 hour experiment.

Repair the complete update audit, preferably by adapting/reusing the existing `learning_check` for the learner-only sample set. Retain distinct pre-update and post-update model states while recomputing summaries. Check phase/player sample counts, parameter change, advantage normalization inputs, initial entropy/value error, final KL/value error and KL stopping. Keep the intermediate-epoch limitation explicit rather than claiming full gradient replay. Add controls that require rejection of these mutations and a valid masked-update fixture that passes.

Reproduction: `tmp/p3bj-independent-review-01/test_review_gaps.py`, two `test_training_auditor_rejects_corrupted_update_receipt` cases. They currently fail with `DID NOT RAISE`; their audit output files demonstrate the false accepts. No battle reset, optimizer update or launch authority was used by these controls.

### P2 — Learned-policy parity omits OTS and learner side 1

`src/doubles/selfplay/experiment_design.py:86–89` requests the first four rows of `schedule` for every seed. The resulting frozen parity contexts are always:

- CTS, learner side 0, teams `(0,0)`.
- CTS, learner side 0, teams `(1,0)`.
- CTS, learner side 0, teams `(2,0)`.
- CTS, learner side 0, teams `(0,1)`.

Both arms repeat those strata for all three seeds. Thus all 48 proposed native/reference executions miss OTS, learner side 1 and every pairing with team 2 in the second team slot. The diagnostic's four-context parity schedule has the same limitation. The learned models will be trained and evaluated in both information modes and both roles, so the reference comparison should cover them too.

Use an explicitly stratified parity sample and assert its coverage across the frozen proposal and diagnostic. A simple complete option is 36 contexts per arm/seed, covering all nine ordered pairings × two modes × two learner sides. That adds 384 backend executions to the current proposal, giving **37,488 total**, about a 1% workload increase. A smaller balanced design is also possible, but its omissions must be intentional and tested. Keep paired native/reference contexts identical and preserve seed-domain separation.

Reproduction: `test_parity_covers_both_information_modes_and_learner_roles` in the same review control file. The frozen schedule returns only `{'cts'}` and only learner side 0.

## What passed independently

- **164 existing targeted tests passed**, 159.23 seconds in pytest, about 160.61 seconds under the outer guard. No failures or skips in that suite. The three additional review controls intentionally expose the two findings; they are not included in the 164 passes.
- The passive P3BJ diagnostic audit reproduced **276 executions / 3,715 boundaries / 6,565 actor decisions**, both roles' behavior values/probabilities, learner-only GAE, saved RNG consumption, recovery hashes and the existing parity comparisons. It ran no battles or optimizer steps. Guarded outer duration was about **68.09 seconds**.
- The proposal/release bindings, frozen source copies and all **340 current bound source files** verified. All 327 accepted execution sources and three P3BI auditor files remain unchanged. One of those auditor files is imported into the new 340-file closure; the old standalone audit CLI/test are preserved separately. The roadmap also remains unchanged during these checks.
- The canonical experiment output and global one-use claim remain absent. Runtime authority still rejects the pending template. No new reference teams were admitted.
- The completed P3BI pilot passed an independent full re-audit in about **128.53 seconds**: 360 total backend executions / 5,342 boundaries, including 144 primary games, four primary PPO steps, second-round recovery and paired evaluation. Its learning summaries and checkpoint evidence reproduced. This remains a valid functional learner foundation; the findings concern the new long-run auditor and parity design.

Review tooling had two failed metadata assertions before the corrected pin check passed: the preservation file contains the roadmap plus three auditor files, and only the imported auditor module belongs to the new source closure. These were mistakes in this review's inventory expectations, not source drift or product failures. All attempts and command exits are retained.

## Experiment and cohort assessment

The proposed larger step is appropriate: three independent seeds, latest-policy and frozen-population arms, 64-game rollouts, one learner role per game, and up to 768 primary optimizer steps. The controller keeps frozen opponents out of loss/advantage normalization and records their versions. Final holdout selection is fixed; exploratory development checkpoint selection does not alter the primary final-checkpoint endpoint. Recovery replays and paired backends do not inflate independent sample counts.

The 7–11 hour estimate includes training collection, serialization, packing, updates, evaluation, recovery/startup and the full passive audit. Its stage sum is 24,808 seconds (6.89 hours), so the planning range is reasonable as a provisional extrapolation. It is not a measured full run. Changed policies can lengthen episodes and increase storage; retain the declared 12-hour host cap and disclose sampled CPU/RSS/storage limits. Refresh resource checks at launch. Do not present the isolated CUDA gradient speedup as an end-to-end gain.

The **32-family reference route is useful progress**, with actual reference actor/model diagnostics on all selected teams in both information modes. It is still an unadmitted integration route, as reported. These games do not certify all public-observer semantics or native support. Keep any reference-only admission explicit and separate from the native certificate. Do not let broad native mechanics work delay the already useful restricted learning experiment once its two review findings are fixed.

The three-seed bootstrap and comparisons against initial/uniform can demonstrate restricted learning, with the stated small-cluster limitation. They cannot establish competitive strength or validate the whole corpus. Report per-seed outcomes and uncertainty, including negative/inconclusive results; do not expand the run after seeing an unfavorable result.

## One consolidated next delivery

Fix both findings, add positive and mutation controls for the completed worker-to-auditor path, freeze the final parity design and exact revised budget, and rerun the affected integrated diagnostics/audits **as one repair package**. Reuse the accepted P3BI execution and unchanged mechanics evidence. Do not split audit repair, parity preparation, timing checks and resealing into separate milestones or repeat the full mechanics campaign.

The next integrated review should establish one launch-ready package. Keep technical acceptance distinct from explicit approval of the long compute budget. Once that budget is approved, complete all six training runs, recovery, development/final evaluation, artifact audit and one learning verdict in a single execution milestone. New source changes or a genuine failure can require correction; successful internal phases should not create new user approval stops.

Production sources, existing proposals and original failure evidence were preserved. Admission remains three teams; no long experiment launched; competitive strength remains unmeasured.
