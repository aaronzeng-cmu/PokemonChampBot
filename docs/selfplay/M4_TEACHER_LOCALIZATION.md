# Milestone 4 teacher development: where does teacher-512 still trail the heuristic? (diagnostic)

November 26, 2026 · roadmap [milestone 4](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · follows the [long-PPO diagnostic](M4_LONG_PPO.md) · diagnostic only

This repeats the [localization study's](M4_POLICY_ERRORS.md) phase swaps on the same frozen contexts (`tmp/selfplay-m4-errors-01/basis`: the value diagnostic's 96 spent training families, 384 contexts per ancestry, against the original heuristic on Pikapro). The learner is now each original ancestry's teacher-512 final instead of P3BS. The reserved 64-family panel is not used. [Report](../../tmp/selfplay-m4-teacher-errors-01/analysis/report.json) (sha256 `d0924d50…`) · [Driver](../../scripts/selfplay_m4_teacher_errors.py)

| Decisions handed to the heuristic | Teacher-512: score | Gain over the unswapped learner (points) | Changed per game | P3BS (earlier): gain |
|---|---|---|---|---|
| None | 48.5% | — | 0 | (41.5%) |
| Preview | 52.3% | **+3.8 (−6.2 to +13.7)** | 0.98 | +4.4 |
| Opening (turns 1–2) | 49.7% | +1.1 (−4.6 to +6.9) | 0.97 | +3.6 |
| Middle | 49.9% | +1.4 (−2.0 to +4.8) | 0.51 | +1.4 |
| Endgame | 48.8% | +0.3 (−2.7 to +3.3) | 0.72 | +0.3 |
| Replacement | 49.1% | +0.6 (−1.7 to +3.1) | 0.23 | −0.2 |
| All (heuristic mirror) | 54.5% | +6.0 (−4.9 to +16.4) | 3.28 | +13.0 |

**The teacher closed about half of P3BS's gap to the heuristic, mostly in the opening.** Preview is now the largest remaining single-phase gap. Teacher-512 still picks a different preview order from the heuristic in 98% of games. Preview is a 360-way ordered choice, and preview states were only about one in eight of the 4,096 teacher states, so the warm start barely learned it. No phase clears its lower bound, so the next change is a hypothesis to test: a preview-focused imitation stage. The roadmap names "a new preview head" as a candidate change earning promotion through fresh full games.

**Execution.** 8,064 games in 12 min, three ancestries in parallel, with the run-time typeless patch for the scripted opponents.

## Follow-up: a preview-focused imitation stage (diagnostic)

From each teacher-512 final: 512 supervised steps (batch 64, separate optimizer, PPO moments untouched) on preview-only original-heuristic labels. The labels came from all 3,072 P3BS-visited preview states in the critic comparison's training games (the milestone 3 pool families; no reserved team). The tuned policy played exactly the long-PPO diagnostic's evaluation contexts and was paired with that study's stored teacher-512 scores. [Report](../../tmp/selfplay-m4-preview-01/analysis/report.json) (sha256 `779fc2ab…`) · [Driver](../../scripts/selfplay_m4_preview_teacher.py)

| On 1,152 contexts per opponent | Original heuristic | Conservative variant |
|---|---|---|
| Teacher-512 | 48.4% | 44.2% |
| Teacher-512 + preview stage | 46.6% | 45.7% |
| Preview stage − teacher-512 | −1.8 (−9.4 to +5.5) | +1.5 (−5.8 to +9.1) |

**No gain.** Validation agreement with the heuristic's preview order rose only from 8–12% to 21–27%. Preview states are few and repeat, because the same team pairs recur, so imitation does not carry the heuristic's preview rule to new teams. The +3.8-point preview gap is reachable only by playing the heuristic's preview rule itself, not by learning it this way.

**Where teacher development stands on spent data.**
- **Stronger imitation:** flat.
- **Longer PPO:** about +2 points by round 48, then flat.
- **Preview imitation:** flat.

All teacher variants sit at 46–50.5% against the original heuristic, whose own mirror on these families is 54.5%. Milestone 4's exit needs a *lower* bound above 50% against that heuristic. With the replication's precision (±4.4 points on the absolute score), that means a point estimate of about 55% or more: playing at least as well as the heuristic itself on these contexts. None of the cheap levers tried reaches that.

## Follow-up: playing the heuristic's preview rule (diagnostic)

Imitation did not learn the preview rule, so this plays it directly. The learned policy makes every decision except team preview, where the original heuristic's preview order is played. That makes a hybrid player, a learned network plus a fixed preview rule. The roadmap's "new preview head" covers this as a candidate component.

- **Arms.** The long-PPO diagnostic's round-24 (teacher-512) and round-48 checkpoints, each with the heuristic preview.
- **Panel.** Exactly the long-PPO evaluation contexts (96 spent families, 384 per ancestry and opponent, both opponents, Pikapro), paired with that study's stored unswapped scores.
- **Reading.** The development rule for the reserved panel asks for a clear gain over teacher-512 against both opponents and a score above 50% against the heuristic. The round-48 hybrid is the candidate: its absolute crossed interval against the heuristic is reported too.
- **The reserved 64-family panel** is not used.

[Driver](../../scripts/selfplay_m4_preview_hybrid.py) · [Report](../../tmp/selfplay-m4-hybrid-01/analysis/report.json) (sha256 `a939f24c…`)

| On 1,152 contexts per opponent | Original heuristic | Conservative variant |
|---|---|---|
| Parent (P3BS) | 39.2% | 38.2% |
| Teacher-512 (round 24) | 48.4% | 44.2% |
| Round 48 | 50.5% | 46.3% |
| Teacher-512 + heuristic preview | 52.3% | 48.5% |
| **Round 48 + heuristic preview** | **53.3%** (41.3 to 65.4) | **48.6%** (35.7 to 61.7) |

| Contrast (points, crossed 95%; per-ancestry means) | Heuristic | Variant |
|---|---|---|
| Teacher-512 + preview − teacher-512 | +3.9 (−6.1 to +13.5; 4.7, 2.3, 4.7) | +4.3 (−6.3 to +15.7; 3.4, 0.3, 9.4) |
| Round 48 + preview − round 48 | +2.8 (−6.3 to +11.9) | +2.3 (−9.4 to +13.9) |
| **Round 48 + preview − teacher-512** | **+4.9 (−5.4 to +14.9; 3.9, 4.9, 5.7)** | **+4.4 (−7.1 to +16.4; 2.9, −0.3, 10.7)** |
| Round 48 + preview − parent | +14.1 (+1.9 to +25.9) | +10.4 (−0.6 to +21.2) |

**The best spent-data result so far, and borderline on the development rule.** The round-48 hybrid is the first variant above 50% against the heuristic, and it gains on both opponents. That holds against the variant too, whose preview rule it does not copy. Its gain over teacher-512 is close in size to the original teacher study's spent-data result (+5.2 and +3.1), which the replication later confirmed at +6.9 and +7.4. Every ancestry gains against the heuristic, and two of three against the variant (the third is flat). The crossed intervals are wide, about ±10 points, because a fixed preview rule helps some team pairs a lot and others not at all. On spent families the gain cannot be shown with a positive lower bound. The heuristic point estimate (+4.9) sits just under the replication's +5 heuristic gate. Whether this counts as "clearly" beating teacher-512 decides whether the reserved panel opens, so that call goes to the owner. The next check is the independent opponent, because the hybrid copies the heuristic's own preview.

**Execution.** 4,608 games in 8.7 min, three ancestries in parallel. Every game swapped the learner's preview order, and it differed from the policy's own choice in about 98% of games.

### Checks before any panel test: independent opponent, precision forecast, reservation preflight

**Independent opponent: the preview gain is a mirror effect.** The same policies played the independent helper player (`helper-max-damage-v1`, never used in training, sharing no code with the heuristic) on the long-PPO heuristic contexts. [Report](../../tmp/selfplay-m4-hybrid-helper-01/analysis/report.json) (sha256 `fb6b26e4…`) · [Driver](../../scripts/selfplay_m4_hybrid_helper.py)

| Against the helper (1,152 contexts) | Score | Heuristic preview − same checkpoint (points, crossed 95%) |
|---|---|---|
| Parent (P3BS) | 48.4% | — |
| Teacher-512 | 55.0% | — |
| Teacher-512 + heuristic preview | 53.6% | −1.5 (−10.2 to +7.4) |
| Round 48 | **56.8%** | — |
| Round 48 + heuristic preview | 54.8% | −2.0 (−10.1 to +6.3; all three ancestries negative) |

The heuristic's preview rule helps only against the two scripted opponents, which share its preview logic. Against an opponent with independent logic it costs about 2 points. So it is not a candidate. Round 48 without the hybrid is the strongest checkpoint against the helper. The helper's engine failed on 435 of 37,232 calls (1.2%), and those decisions fell back to the first legal action.

**Precision forecast: a reserved-panel test would be underpowered.** The forecast uses variance components from the stored spent-family scores and simulates 9 lineages on the 64 reserved families with rotated matchups. The crossed interval half-width comes out at about 6 points for both the development contrast and the absolute score. At the observed +4.9, the development contrast's lower bound clears 0 only 12–22% of the time. At a true 53.3%, the exit's absolute lower bound clears 50% only 5–17% of the time. Even at a true 57%, it clears only 25–45% of the time. The family term is large: owner-family SD is about 0.30 on the absolute score and 0.16–0.22 on the contrasts. Clearing the exit on this panel needs a true score near 57% or more against the heuristic. [Report](../../tmp/selfplay-m4-hybrid-sizing-01/report.json) (sha256 `58966e2f…`) · [Script](../research/m4_hybrid_panel_sizing.py)

**Reservation preflight: clean.** This is a read-only scan, run on spent data only. It covered 4,494 JSON receipts of the nine replication lineages (P3BM, P3BO cohorts, teacher datasets, P3BS, and the teacher and control arms), the 5 stage proposals and pools they bind, and explicit intersections of each stage pool (P3BM 3 teams, P3BO and P3BS 32 train teams each, historical PPO 32). None contains any of the 79 reserved team IDs or 134 family aliases. A positive control confirmed that the scanner finds known IDs. Game files carry content hashes, not team IDs, so they are covered through the pools. The panel stays unplayed, and the check can be reused when a candidate qualifies. [Report](../../tmp/selfplay-m4-panel-preflight-02/report.json) (sha256 `0f1660c2…`) · [Script](../../scripts/selfplay_m4_panel_preflight.py)

**Decision under the owner's rule: the panel stays unopened.** The hybrid fails the independent-opponent check, and a panel test of it would most likely be inconclusive.
