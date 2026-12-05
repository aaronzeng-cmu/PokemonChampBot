# P3CC scheduled single override

November 24, 2026 · America/New_York · design frozen before any P3CC game

**Stop: no transfer.** Against the original heuristic in 864 fresh paired development contexts, the scheduled single override scored **46.41%** versus **46.30%** for the ordinary P3BS parent. The paired change was **+0.12 percentage points** (crossed-family and ancestry 95% interval **−7.85 to +7.34**), with ancestries at +1.04, −1.39 and +0.69. It changed 816 battles, but 671 outcomes tied, 97 improved and 96 worsened. By scheduled request the gains were **0.0, +0.7 and −0.3 points**, against held-out training predictions of +5.2, +12.5 and +9.8. The live law exactly matched how the training labels were generated, so this is the cleanest test the P3CA labels allow, and the held-out root gains did not reproduce in play. Per-battle rule time was 17.4 ms at p95. The secondary stayed closed and all 55 final families remain sealed. [Play summary](../../tmp/selfplay-p3cc-play-01/results/summary.json)

## Execution

Calibration took 90 s and play 681 s (1,728 primary and 18 cold-restore games), both with clean v3 exits and released power holds. The play process reproduced the calibration's cold application signature at all three scheduled ordinals. The passive audit took 168 s and rebuilt all 1,812 games' receipts, the head and the summary, creating no new games. Mode and side strata were +1.85 and −4.63 in closed-sheet play and +3.70 and −0.46 in open-sheet play. No first override was held by a request correction. [Audit](../../tmp/selfplay-p3cc-audit-01/run-manifest.json)

## What this closes

P3BZ, P3CA, P3CB and P3CC all tried to improve the frozen P3BS policy by reranking a few legal joint actions with a scorer trained on single-deviation terminal labels from archived forks. The whole-battle results were +2.78, −7.29, +4.34 and +0.12 points, all inside wide intervals around zero. The best design (P3CB, +4.34) is not reproduced by the law that matches the labels (P3CC, +0.12), so P3CB's gain is most plausibly noise. Training-side estimates were consistently optimistic. Held out, the scorers gained +5 to +9 points per root, but those intervals reached about −2, labels had reliability 0.68, and there were only 144 roots across 32 families. At this data scale, root-label reranking is unlikely to produce a measurable strength gain, and this line should close. Future strength work should change what the policy learns: training signal, opponent diversity, or search with actor-visible information. More reranking heads over the same labels are not the lever.

## Question

Each P3CA training label is the whole-battle score after **one** deviation at a scheduled learner move request (first, second or third), with the ordinary parent continuing. P3CB allowed one override per battle but spent it at the first request that cleared the margin. That skewed overrides toward the first request, where held-out training gain is weakest. P3CB realized +4.4 points within changed battles, against +8.2 per changed root in training. P3CC applies the label law exactly, with the strongest head supported by training-only selection. If labels transfer, the whole-battle gain should approach the held-out root gain. [P3CB result](P3CB_SINGLE_WINDOW_OVERRIDE.md)

## Training-only selection (zero games)

Nested family-held-out selection compared ten configurations: weighted ridge on the 10 cheap or all 48 features at five penalties, and nine anchored RBF kernel ridges on the cheap features. Each was tried at four margins. Every top configuration used the **10 cheap features**: parent log-probability, tactical score, and counts of damage, switch, support, focus, split, guard, ally-target and mechanic actions. The honest estimate for the selection procedure was **+8.75 points per root** (95% −1.52 to +20.2), against +5.28 for P3CA's 48-feature head. The variants were within noise of each other, and RBF collapsed to +2.5 at the 0.06 margin. P3CC therefore uses the simplest stable winner: P3CA's preregistered ten-input ridge control, unchanged at penalty 24. At margin 0 its held-out root gain is **+9.17**, by scheduled request +5.2, +12.5 and +9.8. [Selection report](../../tmp/selfplay-p3cc-design-01/head-selection.json) · [Script](../../tmp/selfplay-p3cc-design-01/head_selection.py)

## Frozen design

- **Head.** Ten-input ridge, penalty 24, refit on all 144 sealed P3CA training roots through the audited P3CA lineage. The head hash is recorded in each plan. It is applied at margin 0, so any positive estimated gain overrides. The menu, features and fallback are P3CA's.
- **Law (`p3cc-scheduled-single-override-v1`).** Every context carries `override_ordinal = row index mod 3`, balanced over ordinals and over mode and side. The head is consulted only on the learner's scheduled move request. Every other learner action is the parent's own draw. The parent arm consults the same request for diagnostics only.
- **Primary.** 864 fresh paired development contexts against the original heuristic, 288 per ancestry. The gates match P3CB: at least +5 points, a crossed-family and ancestry 95% lower bound above 0, at least two positive ancestries, a −5 ancestry floor, at least 32 changed contexts, and value-arm rule time of at most 50 ms per battle at p95.
- **Conditional secondary.** Only if the primary passes: 192 paired contexts against the frozen conservative tactical opponent, with P3CB's secondary gates. Advancing needs both.
- **Diagnostics.** Gain, reach and changes by scheduled ordinal, compared with the held-out +5.2, +12.5 and +9.8.
- **Bounds.** As in P3CB: a v3 calibration with the held-choice fixture, ordinary-sampler parity and three cold-restore contexts per ancestry (one per ordinal). Then a v3 play stage that must reproduce the cold signature, and a passive audit. The total is held to two logical hours. The 55 unexposed final families stay sealed.

## Reproduction

From Git Bash at the repo root, source `tmp/selfplay-p3ca-held-repair-01/launch-env.sh`, then run `scripts/selfplay_joint_value_scheduled.py` with `prepare-calibration`, `prepare-play --calibration <result>`, `run --plan <basis> --sha256 <hash>`, and `audit --play <dir> --out <dir>`. [Module](../../src/doubles/selfplay/joint_value_scheduled.py) · [Tests](../../tests/selfplay/test_joint_value_scheduled.py) · [Test receipt](../../tmp/selfplay-p3cc-design-01/tests-02.xml)
