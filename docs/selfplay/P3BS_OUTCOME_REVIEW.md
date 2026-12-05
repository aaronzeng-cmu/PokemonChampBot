# P3BS independent outcome review — 2026-10-31

**Accept the completed restricted useful-improvement result.** No discrepancy was found in the sealed outcome evidence, raw game results or statistical verdict. This accepts the historical result, not a new launch, deployment, admission expansion or competitive-strength claim.

Reviewed final release: `tmp/selfplay-p3bs-long-final-release-01/run-manifest.json`, SHA256 `b74b08ddbae5714f7f4312f2b56ede3c33d187a81492a32a6c1fca72575d7ec3`. Independent evidence: `tmp/p3bs-outcome-review-01/audit-result.json`. Sealed review: `tmp/p3bs-outcome-review-01/review/run-manifest.json`.

## Result and interpretation

The frozen typed-teacher-mixed primary arm scored **44.66%** against the original heuristic, versus **17.84%** for its matched P3BO parent. The paired gain is **26.82 percentage points**, with the exact reproduced crossed-family/ancestry 95% interval **16.48–36.60 points**. Its lower bound exceeds the prespecified 10-point useful-improvement threshold. All three ancestry gains are positive: **26.56, 24.61 and 29.30 points**. This is a valid positive result on the restricted benchmark.

The absolute-score interval is **35.77–54.24%**. The point estimate and lower bound fail the 50% competence criterion; the interval includes 50%, so this is not proof that true performance is below 50%. Three ancestries and sixteen final families constrain generalization.

The heuristic variant remains difficult: **39.97%**. Frozen predecessor and ensemble scores are **84.24%** and **84.64%**. Those neural opponents are much easier for the learned policy and should not substitute for the heuristic result. All comparisons except the declared primary remain secondary.

The descriptive final heuristic scores of the other trained arms were **17.58% control**, **16.02% mixed** and **14.97% teacher-mixed**. The successful typed pipeline is the appropriate candidate for continued development. These results do not isolate representation features from added capacity, teacher fitting or PPO. In particular, P3BS lacks a matched typed warm-only battle-strength endpoint; do not attribute the entire 26.82-point gain to PPO.

## Independent evidence checks

- Verified the exact final release, complete result/audit artifact membership and hashes, proposal/review/launch/claim/helper lineage, **388 source bindings** and preservation of all **360** accepted base sources.
- Verified **17** durable normal execution, recovery and finalization exits, released power holds and absence of recorded resource violations, owned cleanup or surviving descendants.
- Read every compressed nominal game, verified its storage hash/size, completeness, raw rewards and boundary/decision receipts: **47,424 executions / 485,521 boundaries**. This inventory preserves actor bytes through artifact hashes; it is not a new complete per-action behavior-inference audit.
- Independently reconstructed all **24,960 evaluation rewards** from raw saved games and checked every scheduled endpoint through the frozen statistics reader. **All reported statistics reproduced exactly**, including the primary, absolute competence, neural non-regression, arm contrasts and mode summaries.
- Reconciled **34 historical mandatory correction verification replays / 476 boundaries**, giving **47,458 physical executions / 485,997 boundaries**. Checked the stored correction traces; no naturally corrected primary training games occurred. The verification replays have no additional learning or inferential credit. This review did not run these battles again.
- Recomputed **nine** selected saved PPO objective/model/optimizer/RNG audits over **576 training-game records**: the first teacher-mixed update and first/final typed updates for each of the three ancestries. This covers both representations, all ancestries and the post-supervision boundary. All passed. The sealed production audit's **288 update audits**, six supervised-fit replays and twelve cold recoveries remain hash-bound historical evidence; this review did not rerun all of them or replay every intermediate gradient.
- No new simulator execution, campaign optimizer step, production policy promotion or admission change was performed. Test-only synthetic gradient/replay work is separate from the read-only outcome audit and carries no campaign training credit.

## Test environment limitation

All **303 current tactical tests** passed in the expanded test command. One additional legacy scheduling test passed, followed by **three setup errors** in `test_experiment_update_audit.py`; the command therefore correctly exited 1 rather than being reported as a fully passing expanded suite.

The legacy fixture requests the historical three-team native capability. Its runtime environment binding differs from this reconnected session: the certificate binds `CONDA_PREFIX` and `PATHEXT`, whereas the initial session binding contains only `PATHEXT`; Python and Node executable hashes still match. Supplying the executable environment's prefix alone did not reproduce the sealed digest. No guard was weakened and no old certificate was regenerated. The exact difference and failed command are preserved. Restore or explicitly review the native execution environment before relying on that legacy suite for future native work. This does not invalidate the saved reference campaign or the nine actual-update audits that passed here.

## Next substantial step

Use one integrated two-arm competence package, detailed in `docs/selfplay/P3BT_COMPETENCE_PLAN.md`: preserve all three typed ancestors, compare frozen post-fit and final policies on training/development contexts, prepare refreshed training-state supervision and a harder candidate opponent mixture, and evaluate against a continuation control plus frozen P3BS/warm-only baselines. Select fresh confirmation families; all 16 P3BS final families are now exposed. Keep one prespecified primary endpoint and make the final launch decision on the complete ready package.

The timing evidence favors reducing redundant training/evaluation arms before more kernel work. Primary PPO optimizer work totaled **905.67 seconds / 15.09 minutes**, excluding teacher fits and passive replays. Producer evaluation collection/serialization/behavior checks totaled approximately **7,722 seconds**; producer result construction took **19,920.52 seconds**, compared with the **7.98-hour** main command including its remaining audit/orchestration work. These component clocks are not a new matched benchmark.

At the old quotas, two live arms require **26,304 nominal executions**, **44.5% fewer** than four. Alternatively, doubling their per-arm primary budget to 3,072 games per seed retains the old total primary-game allocation and yields **35,520 nominal executions** before new teacher collection or warm-only evaluations. Measure the actual revised pipeline before promising a finish time. Preserve required audits and correction replay.

Admission remains **3 native / 32 reference teams**. Neither passing this restricted benchmark nor eventually passing its 50% target establishes author-level or ladder strength. Competitive strength remains **unmeasured**.
