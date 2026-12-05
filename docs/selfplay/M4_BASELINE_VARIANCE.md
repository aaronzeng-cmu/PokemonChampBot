# Milestone 4: would a public-information value estimate cut PPO gradient variance? (archived batches)

November 26, 2026 · roadmap [milestone 4](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · follows the flat [large-batch comparison](M4_BIG_BATCH.md) · the owner's November 26 budget note: "first test on archived batches whether a value estimate based on public battle information reduces policy-gradient variance, then run a matched training test if supported" · plays nothing

## Design

- **Data.** The large-batch run's stored learner trajectories (`tmp/selfplay-m4-bigbatch-02`): three original ancestries, 24 rounds of 256 games each, teacher-512 continuing PPO on the historical 32 spent teams. Learner sides only, as PPO trains on them. No development, reserved or final family.
- **Advantage estimates.** All four use the trainer's own GAE (gamma 1, lambda 0.95) on terminal rewards.
  - **Inherited:** the frozen critic's `old_value`, which is what the trainer used.
  - **Constant:** the cross-fitted mean outcome.
  - **Public:** the [value diagnostic's](M4_VALUE_DIAGNOSTIC.md) material and tempo baseline. Its features are the acting player's own exact HP and alive count, the foe's public HP and fainted count, the turn, the sheet mode and the side. It is a logistic fit per preview and non-preview phase, cross-fitted on 5 game-disjoint folds.
  - **None:** the raw return.
- **Variance proxy.** The mean squared advantage E[A²]. A baseline that shrinks it shrinks the score-function gradient's variance proportionally, when the gradient norm is roughly independent of the advantage.
- **Interval.** A cluster bootstrap that resamples ancestries, then games within each drawn ancestry.
- **Frozen reading** (written in the driver before any computation). The public estimate reduces policy-gradient variance if its overall E[A²] ratio against `inherited` has an upper 95% bound below 0.90. A point estimate of 0.80 or less as well makes it worth a matched training test.
- **Smoke.** A code-path check ran on the first round of each ancestry (768 of the 18,432 games) before the full run. Its numbers were seen, and the reading was not changed.

[Driver](../../scripts/selfplay_m4_baseline_variance.py)

## Result

**Supported. The public estimate cuts the mean squared advantage to 0.782 of the inherited critic's (95% 0.773 to 0.790), meeting both frozen conditions. The cut comes from the middle game and endgame. At preview and in the opening, the inherited critic is better.** [Report](../../tmp/selfplay-m4-baseline-variance-01/report.json) (sha256 `b9663c5a…`): 18,432 games, 134,921 learner decisions.

| Phase | Decisions | E[A²] inherited | Public ÷ inherited (95%) | Constant ÷ inherited | None ÷ inherited |
|---|---|---|---|---|---|
| **All** | 134,921 | 0.711 | **0.782 (0.773 to 0.790)** | 1.018 | 1.407 |
| Preview | 18,432 | 0.525 | 1.241 (1.235 to 1.248) | 0.992 | 1.903 |
| Opening (turns 1–2) | 36,864 | 0.619 | 1.073 (1.063 to 1.084) | 1.016 | 1.616 |
| Middle | 19,809 | 0.739 | 0.635 (0.606 to 0.670) | 1.036 | 1.353 |
| Endgame | 29,833 | 0.917 | 0.503 (0.493 to 0.514) | 1.007 | 1.091 |
| Replacement | 29,983 | 0.714 | 0.721 (0.709 to 0.733) | 1.034 | 1.400 |

Brier score against outcomes: inherited 0.243, constant 0.247, public **0.181**.

**What this shows.**
- **Inherited critic:** it barely beats a constant (E[A²] 0.711 against 0.724). PPO's advantages have been close to returns minus a constant, as the [value diagnostic](M4_VALUE_DIAGNOSTIC.md) found.
- **Public estimate:** it knows the material balance, so it halves the squared advantage in the endgame and cuts it by a third in the middle game.
- **Where it loses:** at preview its features are nearly constant (sheet mode and side only), while the inherited critic carries some team knowledge. A combined baseline (inherited at preview and opening, public afterwards) would cut further. That is a separate preregistered change.

**Next, per the owner's note: a matched training test** ([design](../../scripts/selfplay_m4_public_baseline.py), `tmp/selfplay-m4-publicbase-01`). It uses the long-PPO diagnostic's exact 24 training rounds from teacher-512. The control must reproduce the stored round-48 checkpoint bit for bit. The treatment changes only the baseline inside the advantages, using the frozen public estimate fitted on these archived games. The value targets, update and audits are unchanged. The frozen reading: public-48 − round-48 of at least +2 points against the heuristic and the variant, and at least −1 against the helper, earns the staged longer continuation.

## Matched training test

**Missed. The lower-variance advantages do not turn into strength at this budget. The reserved panel stays unopened.** [Report](../../tmp/selfplay-m4-publicbase-01/analysis/report.json) (sha256 `8734fdd9…`) · [Driver](../../scripts/selfplay_m4_public_baseline.py)

The control arm reproduced the stored long-PPO round-48 checkpoint **bit for bit in all three ancestries**, so the comparison is exactly matched: same start, rows, opponents, RNG, value targets and update. The only difference is the baseline inside the learner advantages.

| Score (1,152 contexts per opponent) | Original heuristic | Conservative variant | Independent helper |
|---|---|---|---|
| Round 24 (teacher-512) | 48.4% | 44.2% | 55.0% |
| Round 48, inherited baseline (control) | 50.5% | 46.3% | 56.8% |
| Round 48, public baseline | 49.6% | 45.1% | 57.6% |
| **Public − inherited at round 48** | **−1.0 (−6.6 to +5.1)** | **−1.2 (−8.1 to +4.8)** | **+0.9 (−5.5 to +7.1)** |
| Per ancestry | −1.3, +1.3, −2.9 | +2.9, −5.5, −1.0 | +1.8, −1.6, +2.3 |

**Under the frozen rule** (at least +2 against the heuristic and the variant, at least −1 against the helper) it does not earn a longer continuation. A 22% cut in mean squared advantage did not move 24 rounds of PPO. With advantage normalization and 48 optimizer steps, gradient noise is not what holds this policy near 50%. That agrees with the [4× batch](M4_BIG_BATCH.md), which cut noise another way and was also flat. Every PPO-side change tried from teacher-512 has now been flat: longer training, the opponent mix, the batch size and the baseline.

**Execution.** Fit on 18,432 archived games, then 6 training arms in parallel (24 rounds each, about 22 min), then evaluation of three ancestries against three opponents, 36 min in all.
