# P3CB single-window override

November 24, 2026 · America/New_York · design frozen before any P3CB game

**Stop: positive but below the advancement gates.** Against the original heuristic in 576 fresh paired development contexts, one window-limited override per battle scored **48.96%** versus **44.62%** for the ordinary P3BS parent. The paired gain was **+4.34 percentage points** (crossed-family and ancestry 95% interval **−4.17 to +12.62**). It was positive in all three ancestries (+5.21, +4.69, +3.13). The rule changed 565 battles, improving 95 outcomes and worsening 70. Per-battle rule time was 36.8 ms at p95. The score gate (+5) and lower-bound gate (above 0) failed, so the conditional second-opponent comparison stayed closed. The same scorer lost 7.29 points under P3CA's every-request law. Matching the live law to the label semantics reversed the sign, which supports the multi-override diagnosis. All 55 unexposed final families remain sealed. [Play summary](../../tmp/selfplay-p3cb-play-01/results/summary.json) · [Audit](../../tmp/selfplay-p3cb-audit-01/run-manifest.json)

**Follow-up.** P3CC applied the exact label law, one scheduled override, with the best training-selected head across 864 fresh pairs. It scored +0.12 points (95% −7.85 to +7.34), so P3CB's gain is most plausibly noise. The root-label reranking line is closed. [P3CC result](P3CC_SCHEDULED_SINGLE_OVERRIDE.md)

## Result

The 1,152 primary and 12 cold-restore games ran in one 513 s v3 job with a clean exit and released power holds. Calibration took 87 s. The passive audit took 130 s and rebuilt all 1,224 games' receipts, the application signatures and the summary. Mode and side strata were +3.47 and +13.89 points in closed-sheet play (sides 0 and 1) and +4.17 and −4.17 in open-sheet play. No first override was held by a request correction.

The value arm made its single override on the first move request in 371 battles, the second in 156 and the third in 38. It found no override in 11. The head's mean estimated gain per override was +15.3 points, while the realized gain within changed battles was **+4.42**. That is about half the +8.2 points realized per changed root in the held-out training analysis. Gains by first-change ordinal were +3.2, **+9.6** and −5.3 points. The training analysis also ranked the second request best (+12.9 per root against +1.0 and +1.9). This subgroup pattern is post hoc and needs a fresh preregistered test. Of the overrides, 338 chose a joint action with a support move, 151 a switch and 76 a different attack pair.

### Next comparison

The single-deviation law makes the P3CA head roughly break-even to positive. It misses the bar because the interval is wide and the effect diluted, not because it reverses. The next bounded step should keep this law and parent fallback and target the per-root signal. Options are a preregistered test of the second-request window, more fitted roots per ordinal so the head stops relying on a few families, or a larger confirmation sample. Any variant needs fresh source games or fresh development contexts and a frozen design, and must stay within two logical hours.

Two zero-game checks on the sealed P3CA labels bound the data options:

- **More roots.** Refitting the head on random subsets of each fold's training roots gives a family-held-out root gain of +2.6, +4.1, +5.0 and +5.3 points at 27, 54, 81 and 108 roots. That is roughly one point per doubling, so tripling the source games would likely add about +1.5 per root, and less in whole battles.
- **More streams.** The two continuation streams agree with r = 0.515 on candidate gains, so a two-stream label has reliability 0.68. Four streams would reach 0.81 and eight 0.90.

Neither lever alone is likely to lift P3CB's +4.3 points past the +5 gate with a lower bound above zero. With only eight development families, the crossed-family interval stays wide, about ±8 points at 576 pairs. A credible next step needs a stronger per-root signal, such as a nonlinear or search-based value at the root over denoised labels, rather than more of the same linear head. Picking that direction is a research decision for the next milestone. [Learning curve](../../tmp/selfplay-p3cb-design-01/learning-curve.json) · [Label reliability](../../tmp/selfplay-p3cb-design-01/label-reliability.json)

## Question

P3CA's joint-action value head lost 7.29 points in whole battles. In training it gained +5.28 points per root, held out by family. Its training labels measure **one** deviation at the learner's first, second or third move request, with the ordinary parent continuing. The live rule instead overrode at every move request, 827 times in 288 battles. P3CB asks whether the label semantics transfer to live play when the live law matches them: at most one override per battle, inside the trained window. [P3CA result](P3CA_JOINT_ACTION_VALUE_RESULT.md)

## Training-only evidence

A zero-game analysis of the sealed P3CA labels refits the full head and the ten-input ridge on each family fold. It then scores held-out roots under several override rules. At the frozen 0.06 margin, the full head overrides 93 of 144 roots. It estimates **+13.4 points** per changed root and realizes **+8.2**. The out-of-fold estimates are roughly calibrated, so root miscalibration alone does not explain the P3CA loss. Raising the margin lowers the held-out gain monotonically, from +7.2 at 0 to +1.3 at 0.15. Agreement with the ridge also lowers it, to +3.1 at 0.06. P3CB therefore keeps the head and margin unchanged and changes only the live law. [Analysis script](../../tmp/selfplay-p3cb-design-01/override_calibration.py) · [Report](../../tmp/selfplay-p3cb-design-01/report-01/report.json)

## Frozen design

- **Policies.** Use the three accepted P3BS turn policies, the ordinary sampled preview and the sealed P3CA fit-02 scorer: 48 features, penalty 24, margin 0.06. The scorer is loaded through the audited P3CA lineage. The menu, features and fallback are P3CA's, unchanged.
- **Law (`p3cb-single-window-override-v1`).** The head is consulted only on the learner's first three move-phase requests. Replacements, pivots and preview use the parent. The value arm overrides at the first request where the head clears the margin. After that, the parent plays the rest of the battle and the head is not consulted. The parent arm consults the same window for diagnostics only.
- **Primary.** 576 fresh paired development contexts against the original heuristic: 192 per ancestry, balanced mode and side. The pair comparison is P3CA's repaired `p3ca-first-attempt-credit-v2`. Advancement needs a gain of at least +5 points, a crossed-family and ancestry 95% lower bound above 0, at least two positive ancestries, an ancestry floor of −5, at least 32 changed contexts, and value-arm rule time of at most **50 ms per battle** at p95. The head runs at most three times per battle, so latency is screened per battle instead of per call. P3CA's 15 ms per-call screen would bind the same ~18 ms menu cost regardless of the law.
- **Conditional secondary.** Only if the primary passes: 192 paired contexts against the frozen conservative tactical opponent. It needs +2 points, a lower bound above −5, two positive ancestries, a −5 floor, 12 changed contexts and the same latency screen. Advancing needs both comparisons.
- **Diagnostics.** First-change ordinals, the gain within changed battles against the +8.2 held-out prediction, and the parent arm's would-override rate.
- **Bounds.** A v3 calibration stage runs four whole-game contexts per ancestry against each opponent on training families, the held-choice fixture, ordinary-sampler parity and two cold-restore contexts per ancestry. A separate v3 play stage must reproduce the cold application signature. A passive audit rebuilds every receipt. The play stage is forecast from calibration timing, and the whole design is held to two logical hours. The 55 unexposed final families stay sealed.

## Reproduction

From Git Bash at the repo root, source `tmp/selfplay-p3ca-held-repair-01/launch-env.sh`, then run `scripts/selfplay_joint_value_window.py` with `prepare-calibration --out <dir>`, `prepare-play --calibration <calibration-result> --out <dir>`, `run --plan <basis manifest> --sha256 <hash>`, and `audit --play <play-dir> --out <dir>`. [Study module](../../src/doubles/selfplay/joint_value_window.py) · [Tests](../../tests/selfplay/test_joint_value_window.py)
