# Milestone 4 deliverable: development cross-play panel

November 25, 2026 · roadmap [milestone 4](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · descriptive, decides nothing

The roadmap asks for a cross-play panel made of frozen neural snapshots, the original heuristic, its conservative variant and an independent compatible opponent held out of training. It records opponent provenance, the team-selection rule and scores for both sheet modes. This panel scores every policy milestone 3 and 4 produced against that field. It runs on development families already spent on earlier evaluations, so the 26 unused development families and the 55 final families stay untouched.

## Design

- **Policies (learner side), per ancestry.**
  - P3BS parent.
  - Milestone 3 control and candidate finals.
  - [Heuristic-teacher](M4_HEURISTIC_TEACHER.md) warm-only and candidate.
  - Each PPO arm is restored under its exact lineage contract.
- **Opponents and provenance.**

  | Opponent | Provenance | Relation to training |
  |---|---|---|
  | Original heuristic | `actor-joint-heuristic-v1` (P3BN), actor-only | Primary evaluation opponent; teacher of the teacher arms; 12 of every 64 PPO games |
  | Conservative variant | Conservative `TacticalTeacher` | P3BS's teacher lineage; secondary evaluation opponent |
  | **Helper max-damage** | `helper-max-damage-v1`, new. It uses the live battle helper's damage engine (`src/battle_helper`) and sees only its own actor view: its sets, the public foe record, preview and field | **Never used in training**; shares no code with the heuristic or the teachers |
  | P3BS snapshot | Frozen P3BS final of the same ancestry | The parent itself |

- **Teams.** 64 development families: milestone 3's 32 evaluation families and the teacher study's 32, one team each, from their digest rules. The owner's team sits on the learner side. Sheet mode and side follow milestone 3's index law. That gives 128 contexts per ancestry, and every cell plays the same contexts on Pikapro.
- **Report.**
  - Each cell's score, by sheet mode and ancestry.
  - Every non-parent policy minus the parent, by opponent, with a crossed-family and ancestry 95% interval on paired contexts.
  - The helper's engine call and failure counts. A failed call falls back to the first legal action.
- **Limits.** The families were already used for evaluation, so these scores are descriptive. No archetype labels exist for these teams, so there is no archetype breakdown. The helper does not model damage to its own ally, Mega formes before evolution, or speed order.

[Driver](../../scripts/selfplay_m4_crossplay.py) · [Helper opponent](../../src/doubles/selfplay/helper_opponent.py)

## Result

Descriptive, on 384 paired contexts per cell (128 per ancestry), 7,680 games in 13.2 min. Each entry is the score, then the paired difference from the parent with its crossed-family and ancestry 95% interval, in points. [Report](../../tmp/selfplay-m4-crossplay-01/analysis/report.json) (sha256 `254e57eb…`)

| Policy | Original heuristic | Conservative variant | **Helper max-damage (independent)** | P3BS snapshot |
|---|---|---|---|---|
| P3BS parent | 44.5% | 45.3% | 49.7% | 49.7% |
| M3 control | 47.1% (+2.6, −8.5 to +14.0) | 45.6% (+0.3, −12.5 to +12.5) | 53.6% (+3.9, −8.2 to +15.3) | 48.7% (−1.0, −10.8 to +8.6) |
| M3 candidate | 42.4% (−2.1, −13.5 to +9.3) | 42.2% (−3.1, −17.3 to +9.3) | 52.1% (+2.3, −7.3 to +11.6) | 48.4% (−1.3, −12.9 to +10.6) |
| Teacher warm-only | 48.7% (+4.2, −9.7 to +19.0) | 47.9% (+2.6, −10.3 to +15.5) | 53.4% (+3.6, −8.6 to +16.2) | 54.4% (+4.7, −9.8 to +18.0) |
| **Teacher candidate** | 49.2% (+4.7, −9.2 to +18.1) | 46.9% (+1.6, −12.6 to +15.7) | **56.8% (+7.0, −5.6 to +19.8)** | **56.8% (+7.0, −4.6 to +19.6)** |

**The teacher candidate's lead is not limited to the opponent it imitated.** It also leads the parent against the independent helper player and against the parent itself, both at +7.0. Its smallest lead is against the conservative variant (+1.6), the same weak spot as in its formal test. Every interval includes zero, and these families were already used. So this changes no decision, but it supports funding a replication.

| Policy | Heuristic CTS / OTS | Variant CTS / OTS | Helper CTS / OTS | P3BS CTS / OTS |
|---|---|---|---|---|
| P3BS parent | 40.6 / 48.4 | 43.8 / 46.9 | 46.4 / 53.1 | 42.7 / 56.8 |
| M3 control | 45.8 / 48.4 | 41.1 / 50.0 | 49.0 / 58.3 | 44.3 / 53.1 |
| M3 candidate | 41.1 / 43.8 | 38.0 / 46.4 | 47.4 / 56.8 | 41.7 / 55.2 |
| Teacher warm-only | 45.8 / 51.6 | 44.3 / 51.6 | 51.6 / 55.2 | 47.9 / 60.9 |
| Teacher candidate | 49.5 / 49.0 | 43.8 / 50.0 | 52.6 / 60.9 | 50.5 / 63.0 |

Every policy scores higher with open sheets against the neural and helper opponents. The parent's mirror lands at 49.7%, the expected 50%. The helper's engine failed on 157 of 11,810 calls (1.3%), and those decisions fell back to the first legal action. The helper is a competent but simple opponent: every policy scores 49–57% against it. A stronger independent opponent remains a milestone 7 need.
