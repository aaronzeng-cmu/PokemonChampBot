# Milestone 4: where does P3BS lose to the original heuristic?

November 25, 2026 · roadmap [milestone 4, persistent policy errors](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · design frozen before the full run

The value line is parked ([diagnostic](M4_VALUE_DIAGNOSTIC.md), [critic comparison](M4_CRITIC_COMPARISON.md)). The roadmap's next branch localizes paired losses at preview, targeting, switching and endgame, then chooses one observable cause for a single training change. The original heuristic is the stronger player here: P3BS scores 42–45% against it. So the cleanest paired design asks how much of that gap disappears when, in one phase only, P3BS hands its decision to the heuristic, which sees the same view.

## Frozen design

- **Contexts.** The value diagnostic's 96 training families, used for diagnostics only. Per ancestry there are 384 contexts against the original heuristic, balanced by sheet mode and side, for 1,152 in all. Every arm plays the same contexts, battle seeds and policy seeds on Pikapro.
- **Arms.**
  - `p3bs` is unswapped.
  - `preview`, `replacement`, `opening`, `middle` and `endgame` each replace the learner's decisions in that phase only, with the phases as in the value diagnostic.
  - `heuristic` replaces every learner decision, an upper reference that is effectively heuristic against heuristic.

  A replaced decision is the heuristic's own choice from the learner's actor view. P3BS still draws its sample, so its random streams stay aligned.
- **Report.**
  - Absolute scores.
  - Each arm minus `p3bs`, with the crossed-family and ancestry 95% interval over 1,152 paired contexts.
  - The fraction of learner decisions replaced and the fraction that actually changed.
- **Selection rule.** Among the five phase arms, the cause is the one with the largest paired gain whose lower 95% bound is above 0. If none qualifies, no single phase explains the gap, and the next change targets the policy as a whole.
- **Budget.** 8,064 games, about 18 min with three ancestries in parallel. No development or final family is played.

[Driver](../../scripts/selfplay_m4_errors.py)

## Observation before the run: P3BS never switches voluntarily

The value diagnostic's games contain 16,856 P3BS move decisions, 9,530 of them with a switch on the menu, and **none chose a voluntary switch**. The original heuristic made none in 5,720 either. On 154 sampled P3BS move decisions with a switch available, its policy put a mean total probability of 1.3 × 10⁻¹³ on any switching option (maximum 1.3 × 10⁻¹¹), although switches made up 27% of those menus. The policy has effectively removed switching from its support. A phase swap against the heuristic cannot test this, because the heuristic never switches either, so it is recorded here as a separate candidate cause.

The lineage locates where switching disappeared. On the same 154 decisions:
- **Before the teacher stage.** The three P3BO-era priors and the P3BS learner before its fit put 5.8–7.7% of their probability on switching.
- **The teacher.** The tactical teacher, conservative or not, puts 0.1% of its target mass on switches and never picks one.
- **The final P3BS.** After the typed teacher-mixed training, it is at 10⁻¹³.

**Teacher distillation removed voluntary switching from the policy.** PPO cannot recover it, because a sampled probability of 10⁻¹³ never produces a switch to learn from.

## Calibration

A smoke run of 24 contexts per ancestry on all arms took about 50 s per ancestry end to end. It also showed that a voluntary-switch arm would never trigger, so that arm was removed before freezing.

## Result

**No single phase qualifies, so the gap is policy-wide.** On 1,152 paired contexts, handing every decision to the heuristic raised the score from 41.5% to 54.5%: **+13.0 points (95% −0.2 to +25.5)**, between +10.9 and +14.3 in each ancestry. No single-phase arm cleared its lower bound, so the selection rule picks none. The phase effects add up to +9.7 of the 13 points, and preview and opening together account for about 8 of them. So the heuristic's choices are better across the board, most of all early in the game. [Report](../../tmp/selfplay-m4-errors-01/analysis/report.json) (sha256 `09099cb6…`)

| Arm (decisions handed to the heuristic) | Score | Gain over P3BS (points) | Decisions replaced | Changed per game |
|---|---|---|---|---|
| P3BS (none) | 41.5% | — | 0 | 0 |
| Preview | 45.9% | +4.4 (−7.2 to +15.4) | 13% | 0.99 |
| Opening (turns 1–2) | 45.1% | +3.7 (−2.9 to +11.1) | 26% | 1.32 |
| Middle | 42.9% | +1.4 (−2.3 to +5.1) | 14% | 0.65 |
| Endgame | 41.8% | +0.4 (−3.1 to +4.1) | 24% | 0.80 |
| Replacement | 41.3% | −0.2 (−3.4 to +2.7) | 23% | 0.30 |
| All (heuristic on P3BS's team) | 54.5% | +13.0 (−0.2 to +25.5) | 100% | 3.87 |

The preview interval is wide (±11 points) because the effect of a preview choice depends on the team family. Replacement choices rarely differ (4% of decisions), and when they do they do not matter. The heuristic arm's 54.5% is the matchup baseline for these contexts, not 50%, because each owner family meets a fixed partner family.

**Next change.** Under the rule, the change must target the policy as a whole. The evidence points to one observable cause: on P3BS's own views, the original heuristic's choice is the better decision, across phases. P3BS's own gain (+26.8 points over its predecessor) came from a teacher warm start followed by PPO, and its teacher was the tactical teacher, which also removed switching. The single change, then, is to replace that teacher with the original heuristic on P3BS-visited training states, keeping the same warm-start recipe, and then run milestone 3's control PPO unchanged. The milestone 3 control finals are the matched control. Because the candidate imitates the primary opponent, the conservative-variant comparison is part of the advancement decision, not just conditional. [Design](M4_HEURISTIC_TEACHER.md)

**Execution.** 8,064 games in 11.5 min, three ancestries in parallel at about 90–100 s per arm. No development or final family was played.
