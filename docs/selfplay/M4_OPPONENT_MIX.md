# Milestone 4 teacher development: does a heuristic-heavy PPO opponent mix add strength? (diagnostic)

November 26, 2026 · roadmap [milestone 4](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · follows the [long-PPO diagnostic](M4_LONG_PPO.md) and the [teacher-512 localization](M4_TEACHER_LOCALIZATION.md) · diagnostic only, design frozen before the run

Longer PPO under the standard cycle plateaued near 50% against the heuristic. That cycle gives the heuristic only 12 of every 64 games and spends 40 on self-play. If the plateau comes from too little pressure against the opponent the exit is measured on, a heuristic-heavy cycle should move it. If it doesn't, the opponent mix is ruled out on spent data. This was the long-PPO report's first named lever.

## Design

- **Continuation.** Each original ancestry's teacher-512 final (24 rounds) continues for 24 more rounds under the milestone 3 control law. Only the opponent cycle changes: heuristic 32, self 16 and priors 6/5/5 per 64 games, instead of 12/40/4/4/4. Everything else is the same: 64 games and 2 epochs per round, the historical 32 teams, fresh rows, the final's own optimizer moments and cursor.
- **Comparison at equal budget.** `mix-48` against the long-PPO diagnostic's `round-48`, which is the same start and the same 24 extra rounds under the standard cycle. Also reported: `mix-48` against `round-24` (teacher-512) and against `parent` (P3BS).
- **Panel.** Exactly the long-PPO evaluation contexts: the value diagnostic's 96 spent training families, 384 contexts per ancestry and opponent against the original heuristic and the conservative variant, on Pikapro, with the typeless patch. Scores pair with that study's stored arms.
- **Overfitting guard.** The variant is not in the training cycle. A gain against the heuristic with a loss against the variant reads as fitting to the heuristic, not as strength.
- **The reserved 64-family panel** is not used. The historical training teams were rechecked disjoint from its teams and variants before training.
- **Reading.** A clear gain over `round-48` against both opponents, with the absolute score against the heuristic above 50%, makes the opponent mix the candidate to preregister for the reserved panel. Otherwise the remaining levers are structural: search or planning, model capacity and features, or the exit bar itself.
- **Budget.** About 45 min: 24 rounds per ancestry, three in parallel, then evaluation.

[Driver](../../scripts/selfplay_m4_opponent_mix.py)

## Result

**Flat. The heuristic-heavy cycle matches the standard cycle at the same budget, so the opponent mix is not the lever and the reserved panel stays unopened.** [Report](../../tmp/selfplay-m4-oppmix-01/analysis/report.json) (sha256 `3408dd92…`)

| Score (1,152 contexts per arm and opponent) | Original heuristic | Conservative variant |
|---|---|---|
| Parent (P3BS) | 39.2% | 38.2% |
| Round 24 (teacher-512) | 48.4% | 44.2% |
| Round 48, standard cycle | 50.5% | 46.3% |
| Round 48, heuristic-heavy cycle | 50.1% | 47.4% |

| Contrast (points, crossed 95%) | Heuristic | Variant |
|---|---|---|
| Mix-48 − round 48 | −0.4 (−7.4 to +6.5) | +1.1 (−7.1 to +9.2) |
| Mix-48 − round 24 | +1.6 (−4.6 to +7.6) | +3.2 (−3.4 to +10.6) |
| Mix-48 − parent | +10.9 (+2.5 to +19.6) | +9.2 (+0.8 to +17.9) |

**What this shows.** Playing the heuristic in half the games instead of a fifth does not move the score against it. The PPO plateau near 50% is not a shortage of pressure from the opponent. The ancestries disagree in sign (+1.3, +1.6 and −4.2 against the heuristic), which is the noise level of these contrasts. The variant gain is no larger than its interval, so there is no sign of overfitting either way.

**Execution.** 24 extra rounds per ancestry (1,536 games, 48 PPO steps) in about 19 min, then evaluation, for 24 min in all. The reserved panel was checked disjoint and not used. No development or final family was played.
