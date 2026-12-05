# Milestone 4: a pooled public-feature critic against the inherited head

November 25, 2026 · roadmap [milestone 4, weak value estimates](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · design frozen before the full run

The [value diagnostic](M4_VALUE_DIAGNOSTIC.md) found the frozen P3BS critic uninformative: its Brier error was worse than a constant in every phase, and sibling ranking missed its gate. The roadmap's next step compares a critic with pooled public Dex, active, reserve and field features against the inherited head, with the actor fixed. Only a diagnostic gain earns a matched PPO play test.

## Frozen design

- **Actor.** The frozen P3BS final of each ancestry, never updated. Every critic predicts the outcome of this actor's games. Parameter hashes are checked before and after fitting.
- **Training games.** The 128 milestone 3 pool families (training corpus). None of them is among the diagnostic's 96. Per ancestry, 2,048 games on Pikapro: cycles 0–7 against the original heuristic and cycles 8–15 against the frozen policy itself. Each family meets each sheet mode and side equally. Samples are the learner's decisions in every game, plus both sides in self-play. The target is the Monte Carlo terminal score (γ = 1). Validation for early stopping and the learning-rate choice uses 16 families chosen by a fixed digest ordering; a sample is in validation when its own team's family is.
- **Critic A: inherited.** A copy of the P3BS learner network, with every trainable parameter fitted on value loss only: Brier on (*v* + 1)/2. AdamW at learning rates 3 × 10⁻⁵, 1 × 10⁻⁴ and 3 × 10⁻⁴, batch 128, clip 1.0, up to 12 epochs with patience 3. The best validation state over epochs is kept, and the unchanged start counts as a candidate.
- **Critic B: pooled public features.** `public_critic.PooledCritic`, a 2 × 256 GELU network with dropout 0.1 and Brier loss, at learning rates 3 × 10⁻⁴ and 1 × 10⁻³. It trains with batch 512, weight decay 1 × 10⁻⁴, up to 60 epochs and patience 8. Its inputs total 411 values:
  - Own and foe members pooled separately into active and reserve groups, giving count, mean and max. Each member contributes its public Dex types and base stats, HP fraction, Mega flag, status and boosts.
  - Weather, terrain, field and side conditions.
  - Phase, turn, sheet mode, side and faint counts.
  - Unseen foes.
- **Evaluation.** The diagnostic's stored data, with all 96 families held out from both critics:
  - **Brier.** 17,492 learner decisions in 2,304 games.
  - **Sibling ranking.** 288 roots × 4 siblings × 8 streams. Each critic replaces the leaf estimate, terminal leaves keep their exact score, and the halves, labels, selection gain and concordance are as in the diagnostic. The leaf actors come from a deterministic replay of the diagnostic's collection. The replay's decision, root and continuation records must be byte-identical to the stored ones.
  - **References.** The frozen critic and the fold-held-out material baseline are reported alongside.
- **Gates.**
  - **Diagnostic gain.** A critic X has one when all of the following hold over all decisions:
    - X minus frozen Brier has an upper 95% bound below 0;
    - X's concordance has a lower bound above 0.5;
    - X's selection gain has a lower bound above 0.
  - **Head-to-head.** B is preferred over A when B minus A Brier has an upper bound below 0.
- **Decision.**
  - If B has a diagnostic gain and is preferred over A, or A has none, B earns the matched PPO play test.
  - Otherwise, if A has a diagnostic gain, A earns it: the inherited architecture, trained properly.
  - If neither critic has one, keep the inherited head and park the value line under the roadmap's recovery rule.
- **Budget.**
  - Each replay takes about 11 min and each training collection about 14 min, three in parallel.
  - Fitting takes up to about 25 min per ancestry: 4.4 ms per encoded actor and about 1.8 ms per sample-epoch for critic A.
  - The forecast is about 60 minutes of logical total, under the two-hour limit.
  - No development or final family is played.

[Driver](../../scripts/selfplay_m4_critic.py) · [Pooled critic](../../src/doubles/selfplay/public_critic.py)

## Calibration

Smoke run on training families: 128 games with both opponents in 59 s, while the three replays ran alongside. 1,429 samples loaded in 3 s, and pooled features took 0.35 ms each. Two epochs of critic A on 1,256 samples took 5.6 s.

## Execution notes

- **Replay check.** The first replays (`replay/`) stopped at their identity check. That check compared compressed file hashes, but `gzip.compress` writes the current time into each header, so two identical runs can never match that way. Decompressed, all three ancestries' decision and continuation records were byte-identical to the stored diagnostic, and the roots file matched exactly. So the collection is fully deterministic. The check now compares content and writes the leaf actors first, and the replays were rerun as `replay-02/`. The failed first attempt is kept as evidence; the design is unchanged.
- **Critic A memory.** The first fits (`fits/`) ran out of memory in critic A's first epoch. The training stack caps each process at 2 GiB of CUDA memory, and some 128-sample batches with long contexts exceeded it. Each optimizer step now accumulates gradients over 32-sample microbatches, summing the loss and dividing by the full batch. That is the same frozen 128-sample mean step up to float rounding. Evaluation forwards now use 64 samples. All three ancestries were rerun as `fits-02/`.

## Result

**Under the frozen rule, no critic earns a play test. The near miss is confined to one interval bound, though.**
- **Critic B (pooled public features)** is a real value estimate, and critic A is not. B's Brier error is 0.192 against A's 0.249 (B − A −0.061, 95% −0.078 to −0.045) and the frozen head's 0.260 (−0.073, −0.091 to −0.056). B ties the material baseline overall (−0.001, −0.010 to +0.009) and is best in the endgame (0.131).
- **B's ranking** cleared the concordance gate (0.748, 0.636 to 0.844). It missed the selection-gain gate only because the lower bound of +5.3 points landed exactly on 0.0, and the gate requires it strictly above. With many roots at zero gain, the bootstrap quantile falls on a discrete value. The material baseline's bound in the diagnostic was also exactly 0.
- **Critic A (the inherited network retrained on value only)** reached only the constant base rate. [Report](../../tmp/selfplay-m4-critic-01/analysis/report.json) (sha256 `44d3ab4c…`)

| Brier (lower is better) | All | Preview | Replacement | Opening | Middle | Endgame |
|---|---|---|---|---|---|---|
| Frozen P3BS head | 0.260 | 0.262 | 0.253 | 0.262 | 0.263 | 0.260 |
| Base rate (fold-held-out) | 0.248 | 0.249 | 0.245 | 0.249 | 0.249 | 0.250 |
| A: inherited, value-only retrain | 0.249 | 0.253 | 0.239 | 0.257 | 0.234 | 0.255 |
| Material baseline (7 features) | 0.194 | 0.249 | 0.184 | 0.229 | 0.170 | 0.147 |
| **B: pooled public features** | **0.192** | 0.250 | 0.188 | 0.233 | 0.172 | **0.131** |

B − A is negative in every phase except preview, where both are at the base rate. The largest gap is the endgame: −0.150 (−0.171 to −0.128).

| Sibling ranking (288 roots) | Selection gain (points) | Concordance |
|---|---|---|
| Frozen head (diagnostic) | +2.0 (−3.4 to +9.0) | 0.633 (0.521 to 0.736) |
| A | +3.6 (−2.3 to +11.0) | 0.686 (0.576 to 0.792) |
| B | +5.3 (0.0 to +12.1) | 0.748 (0.636 to 0.844) |
| B − A | +1.8 (−2.2 to +6.3) | +0.062 (−0.055 to +0.182) |

**What this shows.** The inherited encoder cannot give a usable value even when the actor is fixed and the value is supervised directly.
- **The data.** About 20,000 samples per ancestry, up to 12 epochs, three learning rates, every parameter trainable.
- **The curves.** Validation Brier moved from the frozen 0.251–0.264 to 0.235–0.250. The unchanged start was a candidate, and the chosen states came after epochs 2, 5 and 9.

A pooled view of public Dex, member, field and material facts gets most of the attainable accuracy with a small network: about 1 s to fit, against 19–41 min for A. So the PPO value has been missing information its architecture does not expose, not just training steps.

**Cost to resolve the miss.** The selection-gain interval's half-width is about 6.1 points at 288 roots. A fresh panel of 576 roots would bring it to about 4.3 points, below B's +5.3 estimate. That costs one collection of 6,144 continuations per ancestry with leaf actors kept, about 12 min in parallel, plus about 1 min of scoring, with both critics frozen. Following the roadmap's recovery rule, the value line resumes only on that changed budget: a fresh, predeclared ranking panel decided on its own data.

### Execution

The study took 75.6 min of wall time from first launch to report, under the two-hour limit. That includes the two restarts described above.
- **Games.** The three training collections ran in 12.9–13.2 min, playing 6,144 games. The replays took 10.8–11.1 min each.
- **Fits.** Encoding took 160–172 s per ancestry. Critic A fitting took 1,135–2,484 s, with three processes sharing the GPU. Critic B took 2 s.
- **Analysis.** 16 s.

The actor's parameter hash was unchanged after fitting, and the frozen head's predictions on every diagnostic decision reproduced its recorded values. No development or final family was played. [Fits](../../tmp/selfplay-m4-critic-01/fits-02/) · [Basis](../../tmp/selfplay-m4-critic-01/basis/run-manifest.json) (sha256 `67aa8697…`)

## Fresh ranking panel (changed budget)

Design frozen before collection. Driver: [`scripts/selfplay_m4_panel.py`](../../scripts/selfplay_m4_panel.py).

- **Families.** 96 further training-corpus families, outside both the diagnostic's 96 and this study's 128, chosen by a fixed digest ordering.
- **Games and roots.** Per ancestry, 384 games against the original heuristic, balanced across sheet mode and side. Root targets and reservoir capture follow the diagnostic. The first 64 roots per phase in digest order give 192 per ancestry and **576** in all.
- **Continuations.** 4 siblings × 8 streams per root, 18,432 continuations in all, with every leaf actor kept.
- **Critics.** Both are frozen exactly as fitted in `fits-02/` and loaded from `critics.pt`. The frozen head is checked against its recorded leaf values.
- **Primary.** Critic B's selection gain needs a lower 95% bound above 0, and its concordance a lower bound above 0.5. Both are judged on this panel alone.
- **Decision.** If both hold, B's Brier result above and this panel together give B a diagnostic gain, and it earns the matched PPO play test. Otherwise the value line is parked.
- **Also reported.** The frozen head, A, the 4-stream rollout and B − A.
- **Budget.** About 13 min of collection in parallel and about 3 min of scoring.

The smoke run covered 27 roots on all three ancestries end to end, about 54 s each.

### Panel result: critic B misses, so the value line is parked

On 576 fresh roots, 18,368 continuations with no exclusions (eight roots had three legal siblings), critic B's selection gain over the sampled action was **+2.1 points (95% −0.6 to +5.0)**, below the gate. Its concordance cleared it at 0.689 (0.614 to 0.763). Under the frozen rule B has no diagnostic gain, so the inherited head stays and the value line is parked. [Panel report](../../tmp/selfplay-m4-panel-01/score/report.json) (sha256 `1b616b65…`)

| Estimator from half A (576 roots) | Selection gain (points) | Concordance |
|---|---|---|
| Frozen head | −0.2 (−4.3 to +3.6) | 0.592 (0.501 to 0.681) |
| A: inherited, value-only retrain | +0.1 (−3.5 to +3.6) | 0.609 (0.521 to 0.695) |
| **B: pooled public features** | **+2.1 (−0.6 to +5.0)** | **0.689 (0.614 to 0.763)** |
| 4-stream rollout | +2.8 (+0.2 to +6.1) | 0.662 (0.593 to 0.730) |
| B − A | +2.0 (−1.0 to +5.3) | — |

B's gain was the same in every ancestry (+2.2, +2.1, +2.0). By phase it was +2.1 in the opening, +1.0 in the middle and +3.2 in the endgame. B ranked siblings at least as well as a 4-stream rollout here, and better than both inherited variants.

**What limits ranking is the headroom, not the estimator.** On this panel the rollout itself recovers only +2.8 points, about half of the first panel's +6.2. Each root's siblings were the sampled action, the parent's highest-probability action and draws from the parent distribution, so they are mostly near-equal in value. Reranking among them, whether by search or by a scorer, can only reach a few points per decision. That agrees with the earlier search and reranking results (P3CA, P3CD).

**Summary of the value line.**
- The P3BS head carries no outcome information.
- The inherited encoder does not learn it under direct supervision.
- A small pooled public-feature critic matches a material baseline overall and leads in the endgame.

None of that turned into a sibling-ranking gain that clears the bar. The unanswered question is whether B's much lower Brier error, used as PPO's advantage baseline, would cut gradient variance enough to win games. That is a different endpoint from ranking. Resuming the line needs a new discriminating observation, for example a measured advantage-variance reduction on stored PPO batches, before any matched play test.

The panel took 14.7 min from launch to report: 12.4–12.7 min of collection per ancestry in parallel and 107 s of scoring. No development or final family was played.

**What a better baseline could buy PPO.** With Monte Carlo returns, advantage variance is the baseline's mean squared error on the outcome. B's 0.192 against the frozen head's 0.260 is about 26% less variance; against a constant (0.248) it is about 23%. That is worth roughly 1.3–1.35× more games per update. In milestone 3, quadrupling family diversity at a fixed budget moved the score by less than its ±9-point interval. A gain of this size is unlikely to be detectable in a matched play test at the current budget. So parking the line costs little.
