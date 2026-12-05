# Milestone 4 teacher development: does longer PPO after the teacher add strength? (diagnostic)

November 26, 2026 · roadmap [milestone 4](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · follows the [stronger-teacher diagnostic](M4_TEACHER_STRENGTH.md), which missed · diagnostic only, design frozen before the run

The handoff's development-panel decision says: if the stronger teacher misses, keep the reserved panel unopened and investigate another change on spent families. Stronger imitation saturated at about 72% agreement and left both teacher arms near 50% against the heuristic. PPO after the warm start is the cheapest untested lever. The replicated recipe runs only 24 rounds (48 optimizer steps), and milestone 3 found PPO worth about 1 point at that budget.

## Design

- **Continuation.** Each original ancestry's teacher-512 final (from the teacher study, 24 rounds) continues for 72 more rounds under the milestone 3 control law. That is 64 games and 2 epochs per round, the historical 32 teams and the same opponent cycle, on fresh rows. The final's own optimizer moments and cursor are restored under its saved contract.
- **Arms.** `parent` (the P3BS final), then the `round-24` (teacher-512), `round-48` and `round-96` checkpoints.
- **Panel.** The value diagnostic's 96 spent training families. Per ancestry and opponent, 384 contexts against the original heuristic and the conservative variant, on Pikapro, with the run-time typeless patch for the scripted opponents.
- **The reserved 64-family panel** (`config/selfplay/m4_development_panel_01.json`) is not used. Before freezing, its families, family aliases and all team variants were checked disjoint from the evaluation families and the historical training teams.
- **Report.** Absolute scores, plus round-96 − round-24, round-48 − round-24, round-96 − parent and round-24 − parent per opponent, with crossed-family and ancestry intervals.
- **Reading.** A clear gain from 24 to 96 rounds against both opponents, with the absolute point estimate against the heuristic above 50%, makes "teacher + longer PPO" the candidate to size and preregister for the reserved panel. If the gain is flat, the lever lies elsewhere, such as the opponent mix, the value baseline or model capacity.
- **Budget.** About 70 min: 72 rounds per ancestry, three in parallel, then evaluation.

[Driver](../../scripts/selfplay_m4_long_ppo.py)

## Result

**Longer PPO adds at most about 2 points, all within its first 24 extra rounds. Not a clear lever, so the reserved panel stays unopened.** [Report](../../tmp/selfplay-m4-longppo-01/analysis/report.json) (sha256 `e4004594…`)

| Score (1,152 contexts per arm and opponent) | Original heuristic | Conservative variant |
|---|---|---|
| Parent (P3BS) | 39.2% | 38.2% |
| Round 24 (teacher-512) | 48.4% | 44.2% |
| Round 48 | 50.5% | 46.3% |
| Round 96 | 50.2% | 46.5% |

| Contrast (points, crossed 95%) | Heuristic | Variant |
|---|---|---|
| Round 96 − round 24 | +1.7 (−5.6 to +8.8) | +2.3 (−4.5 to +9.3) |
| Round 48 − round 24 | +2.1 (−3.5 to +7.8) | +2.1 (−3.6 to +8.4) |
| Round 96 − parent | +10.9 (+2.5 to +19.3) | +8.3 (−0.3 to +17.0) |
| Round 24 − parent | +9.2 (+0.5 to +17.8) | +6.0 (−2.4 to +14.9) |

**What this shows.** The extra PPO helps a little, about +2 points by round 48, and then plateaus. Teacher development has now hit two ceilings on spent families. Imitation saturates at about 72% agreement, and PPO at about 50% against the heuristic. Both sit below the heuristic's own 54.5% mirror, so the policy still trails the opponent it learned from. The next diagnostic localizes where: the localization study's phase swaps, repeated with teacher-512 as the learner.

**Execution.** 72 extra rounds per ancestry (4,608 games, 144 PPO steps) in about 50 min, then evaluation, for 68 min in all. The reserved panel was checked disjoint and not used. No development or final family was played.
