# Milestone 4 diagnostic: is the frozen critic a usable value estimate?

November 25, 2026 · roadmap [milestone 4, weak value estimates](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · design frozen before the full run

[Milestone 3](M3_BROADER_POOL.md) was flat. Following the roadmap's miss branch, this study tests whether the frozen P3BS critic estimates game outcomes and ranks sibling actions better than a simple public-state baseline. The test uses training data that is disjoint by episode and by family. It plays no development or final family.

## Frozen design

- **Families and folds.** 96 fresh training-corpus families, none in the historical 32 or the milestone 3 pool, chosen by a fixed digest ordering with one team each. They form four folds of 24. Both teams in every game come from one fold.
- **Part A: outcome data.** Per ancestry, the P3BS final plays 768 games on Pikapro, 192 per fold. Each family meets each sheet mode, side and opponent equally often. The opponents are the original heuristic (cycles 0–3) and the frozen policy itself (cycles 4–7). Every learner decision records the frozen critic value *v* and the game's terminal score (1, ½ or 0). The critic has γ = 1, so its win probability is (*v* + 1)/2.
- **Phases.** Preview; replacement (any non-move request); opening (move requests in turns 1–2); endgame (a move request with at most four combined standing members); middle (all other move requests).
- **Baseline.** Logistic regression per phase on soft terminal scores, fitted on the other three folds (L2 1.0, intercept unpenalized). Its features come from the acting player's own view: own and foe standing members, own exact HP and foe public HP (unseen foes count as full), turn, sheet mode and side. The preview model uses only sheet mode and side. A per-phase Platt recalibration of *v* (same cross-fitting) and the fold-held-out base rate are reported alongside.
- **Part B: sibling roots.** Each heuristic game gets a target phase (opening, middle or endgame) by a fixed digest ordering. During play, reservoir sampling keeps one qualifying root uniformly: an ordinary simultaneous move request in the target phase, with no held choice and at least two legal joint actions. Only the state at the root decides eligibility. The first 32 roots per phase in digest order give 96 per ancestry and 288 in all. The siblings are the learner's sampled action, the parent's highest-probability action and Gumbel-top-k draws from the parent distribution, up to four in total. Each sibling is forked from a snapshot of the root and played in eight continuation streams. The forked views must reproduce the root views exactly, checked by digest. Battle RNG and policy seeds are shared across siblings within a stream. The learner continues with the frozen policy and the opponent is the original heuristic.
- **Estimators and labels.** For each sibling, halves A (streams 0–3) and B (4–7) are independent. The **critic** estimate is the mean over half A of the win probability at the first subsequent learner decision, or the terminal score when the game ends first. The **baseline** estimate uses the same leaves with the out-of-fold model for the root's fold. The **rollout** estimate is half A's mean terminal score, a same-budget reference. Labels are half B's mean terminal score, and the halves are then swapped and averaged. **Selection gain** is the label of each estimator's top sibling minus the label of the sampled action, with ties going to the sampled action. **Concordance** is the agreement rate on sibling pairs whose labels differ. Roots where a forced sibling was rejected by a hidden-information correction are excluded and counted.
- **Intervals.** Every interval is the crossed-family and ancestry 95% bootstrap. A Brier unit is a game's mean paired difference within a phase, and a ranking unit is a root.
- **Gates.** Ranking is **reliable** only if all of the following hold:
  - the critic's concordance has a lower bound above 0.5;
  - its selection gain has a lower bound above 0;
  - the baseline's concordance is not significantly above the critic's (the baseline-minus-critic lower bound is not above 0).

  Brier is **adequate** if the critic-minus-baseline difference over all decisions has an upper bound below 0, and no phase has a lower bound above 0.
- **Decision.**
  - Reliable ranking and adequate Brier mean the value is adequate, and work moves to the persistent-policy-error branch.
  - Reliable ranking with a Brier miss also moves to the policy-error branch, with the calibration miss recorded.
  - Weak ranking triggers the roadmap's next step: a critic with pooled public Dex, active, reserve and field features against the inherited head, with the actor fixed.
- **Descriptive development check.** The stored milestone 3 parent games are rescored with the critic and a baseline refitted on all milestone 4 decisions: 576 games on the pinned reference, development families, no new games.

[Driver](../../scripts/selfplay_m4_value.py). Snapshots use a new additive `clone` operation in the [view bridge](../../scripts/pikapro_view_bridge.js) and `PikaproGame.snapshot`, which forks the battle with Pikapro `fork(seed)`. The sources before the change are archived at `tmp/selfplay-m4-value-01/pre-change-sources/`.

## Calibration and forecast

A smoke run on training families used 24 games per fold, 2 roots per phase and all 8 streams, for all three ancestries. Every forked root reproduced both players' views exactly, and the forced siblings were played. Throughput was 0.28 s per Part A game (both opponents) and 0.095 s per continuation. The recorded critic values matched a fresh forward pass of the frozen checkpoint to within 1.5 × 10⁻⁷.

Each ancestry runs 768 games (about 3.7 min) and 3,072 continuations (about 4.9 min). With the three ancestries in parallel, the forecast is about 15 min of wall time, plus about 2 min of analysis. The logical total, including the smoke run, is under 30 minutes.

## Result

**Ranking is weak, and the critic is not a value estimate.** The frozen P3BS critic outputs a near-constant +0.14 (SD 0.08). Its correlation with the final score is 0.06 overall and 0.06 even in the endgame. In every phase its Brier error is *worse than a constant* fold-held-out base rate. The seven-feature material baseline beats it everywhere except preview. The roadmap's next step therefore applies: compare a critic with pooled public Dex, active, reserve and field features against the inherited head, with the actor fixed. [Report](../../tmp/selfplay-m4-value-01/analysis/report.json) (sha256 `6e63a8e3…`)

### Brier error on terminal outcomes

Data: 2,304 games and 17,492 learner decisions on 96 fresh training families. Lower is better; the difference interval is crossed-family and ancestry 95%.

| Phase | Decisions | Critic | Recalibrated critic | Base rate | Material baseline | Critic − baseline |
|---|---|---|---|---|---|---|
| All | 17,492 | 0.260 | 0.248 | 0.248 | **0.194** | +0.072 (+0.055 to +0.089) |
| Preview | 2,304 | 0.262 | 0.249 | 0.249 | **0.249** | +0.014 (−0.002 to +0.030) |
| Replacement | 3,900 | 0.253 | 0.243 | 0.245 | **0.184** | +0.073 (+0.051 to +0.094) |
| Opening | 4,608 | 0.262 | 0.249 | 0.249 | **0.229** | +0.033 (+0.016 to +0.050) |
| Middle | 2,492 | 0.263 | 0.249 | 0.249 | **0.170** | +0.090 (+0.063 to +0.116) |
| Endgame | 4,188 | 0.260 | 0.249 | 0.250 | **0.147** | +0.160 (+0.140 to +0.180) |

The pattern holds against both opponents: overall 0.265 versus 0.199 against the heuristic, and 0.255 versus 0.188 in self-play. Platt recalibration brings the critic only to the base rate, so the problem is missing information, not scale. The development check on milestone 3's 576 stored parent games agrees: critic 0.264, baseline 0.179, difference +0.089 (+0.059 to +0.121), worst in the endgame.

### Sibling-action ranking

288 roots (96 per phase), each with 4 siblings and 8 streams, 9,216 continuations in all, with no exclusions. 21% of leaves ended before the next learner decision.

| Estimator from half A | Selection gain over sampled action (points) | Concordance with half B |
|---|---|---|
| Frozen critic at the next learner decision | +2.0 (−3.4 to +9.0) | 0.633 (0.521 to 0.736) |
| Material baseline at the same leaves | +5.7 (0.0 to +12.9) | 0.746 (0.631 to 0.846) |
| 4-stream rollout terminal mean | +6.2 (+0.7 to +13.9) | 0.709 (0.621 to 0.796) |

Concordance cleared its gate, but much of it comes from the terminal leaves. Selection gain did not clear its gate. The baseline's concordance lead (+0.113, −0.024 to +0.247) was not significant, so that screen passed. By phase, the critic's gains were +1.7 (opening), +0.7 (middle) and +3.8 (endgame) points, against roughly 5–7 for the baseline and rollout. Reranking headroom exists at these roots, about 6 points on the opposite half, but the critic recovers little of it.

**Why.** PPO trains the value jointly with the policy through one shared encoder, at coefficient 0.5 under a shared gradient-norm clip, with only two full-batch optimizer steps per round (304 for P3BS in total). Milestone 3's receipts show the initial value MSE flat at about 0.72 every round. The three P3BO-era priors are equally flat. Recorded values matched a fresh forward pass to within 1.5 × 10⁻⁷, so this is the network, not the plumbing. One consequence: every PPO advantage so far has been close to a Monte Carlo return minus a constant, and any planning experiment that used this critic for leaves (P3CA's one-step diagnostic, P3CD's search) was working without a value signal.

### Execution

Each ancestry's collection took 10.0–10.4 min, run in parallel. Part A took 4.5–4.6 min and Part B 5.3–5.6 min. The analysis took 17 s and the smoke run about 4.5 min, for about 16 min of compute in all. A usage-limit pause between collection and analysis stretched the wall span to 2.6 h, but no work ran during it. Pikapro played 11,520 games in all (2,304 Part A games and 9,216 continuations) plus the smoke. No development or final family was played; the development check only rescored stored games. [Collections](../../tmp/selfplay-m4-value-01/runs/) · [Basis](../../tmp/selfplay-m4-value-01/basis/run-manifest.json) (sha256 `9fa365d5…`)
