# P3BO independent completed-outcome review

2026-10-28. **Accept the completed campaign as a valid, inconclusive learning result. No blocking correctness issue reproduced in the reviewed scope. The useful-gain gate did not pass.** This outcome review grants no extension, training change or new admission.

Original outcome: `tmp/selfplay-p3bo-outcome-release-01/run-manifest.json`, SHA256 `556ffe604293d00d370b8884b29be4a3fb3f64f277004478e7d52796704ec2d8`. Independent review: `tmp/p3bo-outcome-review-01/review/run-manifest.json`. The earlier `P3BO_REVIEW.md` remains the unchanged integration/admission review. Native admission remains three teams; reference training remains the exact 32 reviewed teams. Competitive strength and author-performance replication are unmeasured.

## What the result establishes

The fixed final policies score **58.14%** against their frozen P3BM predecessors on 16 held-out families, with per-seed scores **58.59%, 56.45%, 59.38%**. The estimated gain is **8.14 percentage points**, interval **+0.92 to +14.97**. The prespecified useful gain requires the lower bound to exceed five points, so **inconclusive** is correct. This differs from saying that no improvement was observed. Do not lower the threshold after seeing the result or promote it as a passed useful-learning gate.

Against the heuristic, final score is **10.09%**, versus **9.18%** for the predecessors. The paired change is **+0.91 points**, interval **-3.90 to +6.25**. Against the frozen neural ensemble, final score is **57.10%**, versus **48.31%**, with paired change **+8.79 points**, interval **-1.00 to +18.29**. Neither paired secondary comparison establishes a clear improvement under its reported interval. All these uncertainty estimates remain conditional on three continuation ancestries, the selected family distribution and the frozen opponent suite.

The weakness is also present on training families: final heuristic score **14.97%**, predecessor **11.85%**. Development scores are **14.58%** and **10.94%**. It cannot be explained solely as failure on unseen families. `diverse_campaign.execute` supplied only `current` opponents to training; the stronger heuristic and frozen ensemble were evaluation opponents. Broader teams improved the evaluation's relevance but did not expose the learner to competent opponents during optimization.

The smoke encoder uses identity embeddings and public context rather than dedicated typed static Dex features for type matchups, move power/category and species base stats. The heuristic uses those static facts explicitly. Insufficient tactical grounding and narrow opponent experience are testable explanations, not established causal diagnoses. More model capacity or a longer unchanged self-play run is not justified by these results alone.

## Verification performed

- **179 tests passed independently**, 64.26 seconds pytest / 65.80 seconds guarded wall. Coverage includes diverse learning/coordinates, the resource-observer repair, update-corruption rejection and independent admission/completion controls. Disposable test updates do not count as campaign learning.
- Verified all **360 current source hashes** and their frozen copies, the preserved 345-source P3BM basis through the proposal loader, engine/build/Dex, three corpus splits and the disjoint **32/8/16-family** pools. The exact independent integration receipt, separate human grant, proposal, canonical output and consumed claim agree. Current source and artifact dependencies survived cleanup; no production evidence needed regeneration.
- Rehashed **29,476 execution artifacts / 7.09 GiB**, checked exact artifact membership, normal production CLI/host/outer/recovery exits and power releases, and reconciled **28,560 executions**: 12,288 primary, 14,976 evaluation, 336 calibration, 192 recovery and 768 original/cached reference controls. The adapter controls are reference-versus-reference equivalence, not native support for the 32-team cohort.
- Checked all **192 saved update receipts**, complete rollout membership, ancestral and new step counts, model-change hashes and three exact saved recovery comparisons. The **384 new optimizer steps** exclude the parents' existing 128 steps per ancestry and six replayed steps. The primary learner-decision count is **134,003**. Calibration and learned-control evidence were checked by full artifact hashes and index/receipt consistency; this review did not execute them again.
- Independently decoded **all 14,976 evaluation games**, checked storage size/hash, semantic hash, complete termination and rewards, rebuilt compact outcomes, and reproduced **every final statistical object exactly** from the raw outcomes and frozen schedules. The family/seed bootstrap and useful-gain verdict were recomputed, not inferred from a `passed` flag. There was no new battle or production optimizer work.
- Re-audited **nine actual update boundaries**, rounds 0, 31 and 63 in all three continuations, covering **576 saved training games**. Both-role behavior, expanded learner returns, player RNG advancement, optimizer state and pre/post PPO summaries reproduce. This sampled command took **115.87 seconds**. It does not replace or claim a new complete neural re-audit of all 192 boundaries; the original full audit remains the evidence for the rest. Intermediate gradients were not all independently replayed.

All successful review commands have durable normal exits and bounded process-tree resource records. The first guard invocation found its new captures directory absent and stopped before creating a child; the directory was created before the recorded test command. This was review-helper setup, not a campaign/test failure. The independent evidence helpers are new local review files; closed data were never regenerated or synthesized.

## Development action inspection

Descriptive action counting covered the **192 saved final-policy-versus-heuristic games on development families only**:

- learner: 1,359 damaging and 171 status move selections (11.2% status among categorized moves), 410 switch selections across all phases.
- heuristic: 1,731 damaging and 0 status move selections (0.0% status among categorized moves), 283 switch selections across all phases.

These count selected action slots, not independent games, and include forced choices. Switch counts include replacement/pivot phases. Status moves and ally targeting can be strategically correct; these counts do not establish tactical error rates or that imitating the heuristic is always optimal. Use the saved phase/move breakdown to select training/development cases for the next tactical diagnostics, not to tune on final-family losses.

## Performance and next decision

Captured execution plus automatic audit was **5.076 hours**; separate passive final verification took **124.3 seconds**. Internal execution was **3.646 hours**. Sampled process-tree peak was **6.275 GiB** and observed artifacts **7.095 GiB**, within the frozen caps. Sampling is not a continuous allocation proof.

Optimizer work was **577 seconds / 3.16% of captured wall**. Recorded training components total approximately 117 minutes; evaluation timers total 88 minutes. The roughly 86-minute gap between captured wall and internal execution includes automatic audit, source checks, startup and wrappers; it is not a separately measured pure-audit duration. P3BM and P3BO workloads differ, so 7h49m versus 5h05m is not a matched speedup measurement.

Proceed to the single combined package in `P3BP_TACTICAL_LEARNING_PLAN.md`: development tactical diagnosis, actor-only teacher supervision, mixed competent opponents, a matched continuation control, and multi-seed evaluation/recovery/audit. Keep the admitted cohort fixed while measuring this bottleneck. The plan proposes a bounded three-treatment comparison and identifies a smaller predeclared comparison if calibration makes that unaffordable. It is not launch authority.

Preserve the P3BO final benchmark as a regression result. If adaptive choices use that benchmark, later evaluation must be labeled repeated; new seeds alone do not restore untouched-family status. Select fresh final families before a new confirmatory unseen-family claim. Keep static-knowledge features, supervision and opponent changes separately attributable wherever practical, and require an absolute score as well as a relative improvement before describing competent play.

## Preservation

No learner, execution, validator, model, configuration or old report source was modified. Original outcome and integration releases remain intact. This review adds a report, forward plan and separate review evidence. Handoff and continuation receive a current-status prefix; their prior exact bytes are preserved and bound in this review. Admission remains native three / reference exact 32, and no new campaign was launched.
