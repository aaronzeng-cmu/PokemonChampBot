# Milestone 4 teacher development: does stronger imitation raise absolute strength? (diagnostic)

November 26, 2026 · roadmap [milestone 4](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · follows the [replication](M4_TEACHER_REPLICATION.md) · diagnostic only, design frozen before the run

The replication reopened teacher development. Its teacher scored 47.9% against the original heuristic (95% 43.4 to 52.3). Milestone 4's exit needs a lower bound above 50%. All development families are spent, and the next development panel is the owner's call. This diagnostic ranks one candidate change for that future test, using only families that diagnostics have already used.

## Design

- **The change.** A stronger imitation phase: 16,384 P3BS-visited states and 2,048 teacher steps, against the replicated recipe's 4,096 states and 512 steps. Labels, episode split, separate optimizer and the 24 PPO rounds that follow are unchanged.
- **Ancestries.** The three original P3BS ancestries, whose `teacher-512` finals the [teacher study](M4_HEURISTIC_TEACHER.md) already trained.
- **Arms.**
  - `parent`: the P3BS final.
  - `teacher-512`: the teacher study's finals.
  - `strong-warm`: the strong warm start alone.
  - `strong`: the strong warm start followed by PPO.
- **Panel.** The value diagnostic's 96 training families, used only for diagnostics so far. Per ancestry and opponent, 384 contexts on Pikapro against the original heuristic and the conservative variant. No development, final or untouched training family is played.
- **Report.** Absolute scores, plus strong − teacher-512, strong-warm − teacher-512, strong − parent and teacher-512 − parent per opponent, with crossed-family and ancestry intervals.
- **Reading.** If `strong` clearly beats `teacher-512` against both opponents and its absolute point estimate against the heuristic is above 50%, it becomes the candidate for the next development test once the owner names a pool. Otherwise imitation strength is not the lever, and the next candidate comes from elsewhere. For comparison, the localization study measured the heuristic's own mirror on these families at 54.5%.
- **Budget.** About 55 min: warm starts, PPO and evaluation for three ancestries in parallel.

[Driver](../../scripts/selfplay_m4_teacher_strength.py)

## Result

**Stronger imitation is not the lever.** Four times the imitation data and steps left both opponents where the replicated recipe had them. [Report](../../tmp/selfplay-m4-strength-01/analysis/report.json) (sha256 `63afb473…`)

| Score on 1,152 contexts per arm and opponent | Original heuristic | Conservative variant |
|---|---|---|
| Parent (P3BS) | 41.6% | 39.4% |
| Teacher-512 (replicated recipe) | 50.1% | 45.0% |
| Strong warm only | 50.3% | 47.4% |
| Strong (warm + PPO) | 49.9% | 47.3% |

| Contrast (points, crossed 95%) | Heuristic | Variant |
|---|---|---|
| Strong − teacher-512 | −0.2 (−7.7 to +7.6) | +2.3 (−3.7 to +8.7) |
| Strong-warm − teacher-512 | +0.3 (−7.6 to +8.7) | +2.4 (−4.5 to +9.6) |
| Strong − parent | +8.3 (−0.7 to +17.4) | +7.9 (−0.0 to +16.6) |
| Teacher-512 − parent | +8.5 (−1.3 to +18.4) | +5.6 (−2.0 to +13.6) |

**Imitation saturates.** With 16,384 states and 2,048 steps, validation agreement with the heuristic reached 71–73%, against 66–73% for the 512-step recipe. The network cannot copy the heuristic much more closely, and closer copying does not score more: both teacher arms sit near 50% against the heuristic. That is short of the heuristic's own 54.5% mirror on these families, and short of milestone 4's exit bar of a lower bound above 50% on development families. The next candidate has to add strength beyond imitation. PPO's budget after the warm start is the cheapest untested lever: 48 steps so far, worth about 1 point in milestone 3.

**Execution.**
- Strong warm starts took 21–22 min and PPO about 15 min, three ancestries in parallel.
- The first evaluation crashed with `KeyError: '???'` inside the scripted opponents (kept as `evaluation-failed-01`). A creature became typeless mid-battle, and the sealed heuristic and tactical-teacher type tables have no entry for that type.
- The rerun adds an empty, all-neutral `???` entry at run time (`typeless_opponents`), matching Showdown, where typeless takes neutral damage. Every previously handled state is unchanged.
- Earlier evaluations never met a typeless creature. Future confirmation runs should apply the same patch.
- No development, final or untouched training family was played.
