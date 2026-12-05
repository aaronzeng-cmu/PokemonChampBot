# Milestone 4 teacher development: does a larger PPO batch break the plateau? (diagnostic)

November 26, 2026 · roadmap [milestone 4](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · follows the [opponent-mix diagnostic](M4_OPPONENT_MIX.md) and the [preview hybrid checks](M4_TEACHER_LOCALIZATION.md#checks-before-any-panel-test-independent-opponent-precision-forecast-reservation-preflight) · diagnostic only, design frozen before the run

PPO after the teacher gains about 2 points by round 48 and then stops. The [value diagnostic](M4_VALUE_DIAGNOSTIC.md) found the critic carries no value signal, so every PPO advantage is close to a game return minus a constant. Each update sees only 64 games, so the policy gradient is mostly noise. A plateau from noise should move when each optimizer step sees more games. A plateau from something else, such as capacity, features or the absent baseline itself, should not.

## Design

- **Continuation.** Each original ancestry's teacher-512 final (24 rounds) continues for 24 more rounds of **256 games each**, four times the standard round. Everything else follows the milestone 3 control law: 2 full-batch epochs per round, the standard opponent cycle, the historical 32 teams and fresh rows, with the final's own optimizer moments and cursor. That is 48 optimizer steps, the same as the long-PPO round-48 checkpoint, on four times the games (6,144 against 1,536).
- **Arms.** `big-12` (12 big rounds, 24 steps) and `big-24` (24 big rounds, 48 steps). They are compared with the stored `round-48` (same steps, a quarter of the games), `round-24` (teacher-512) and `parent` (P3BS).
- **Panel.** The long-PPO evaluation contexts: the 96 spent families, 384 per ancestry and opponent, against the original heuristic and the conservative variant. Also the same heuristic contexts against the independent helper player, paired with the hybrid-helper diagnostic's stored scores. Pikapro, with the typeless patch.
- **The reserved 64-family panel** is not used. The historical training teams were rechecked disjoint before training.
- **Reading.** `big-24` − `round-48` clearly positive against the heuristic and the variant, not negative against the helper, and above 50% in absolute terms against the heuristic, makes batch size the lever to scale and size for the panel. The forecast says the exit needs about 57% true. Flat means gradient noise is not the limit, and the next change is representational: capacity or features for policy and value.
- **Budget.** About 90 min: 24 big rounds per ancestry, three in parallel (about 3 min per round), then evaluation of two checkpoints against three opponents.

[Driver](../../scripts/selfplay_m4_big_batch.py)

**Execution note.** The first launch (`tmp/selfplay-m4-bigbatch-01`) stopped at the first round's game write, because the stored-game contract bounds one write and one read to 64 games. The driver now writes and reads each 256-game round in four exact, ordered 64-game chunks, with every receipt check unchanged. The design is otherwise identical. The rerun is `tmp/selfplay-m4-bigbatch-02`.

## Result

**Missed. Four times the games per optimizer step leaves the score where round 48 left it, and slightly lower against the helper. Gradient noise is not what stops PPO here. The reserved panel stays unopened.** [Report](../../tmp/selfplay-m4-bigbatch-02/analysis/report.json) (sha256 `a6d5860d…`)

| Score (1,152 contexts per arm and opponent) | Original heuristic | Conservative variant | Independent helper |
|---|---|---|---|
| Parent (P3BS) | 39.2% | 38.2% | 48.4% |
| Round 24 (teacher-512) | 48.4% | 44.2% | 55.0% |
| Round 48 (48 steps, 1,536 games) | 50.5% | 46.3% | **56.8%** |
| Big-12 (24 steps, 3,072 games) | 49.6% | 45.6% | 54.3% |
| Big-24 (48 steps, 6,144 games) | 50.7% | 45.0% | 53.8% |

| Contrast (points, crossed 95%) | Heuristic | Variant | Helper |
|---|---|---|---|
| **Big-24 − round 48** | **+0.2 (−5.6 to +5.5)** | **−1.3 (−7.4 to +4.8)** | **−3.0 (−9.0 to +2.9)** |
| Big-12 − round 48 | −1.0 (−7.0 to +4.5) | −0.7 (−6.9 to +5.2) | −2.5 (−8.5 to +3.4) |
| Big-24 − round 24 | +2.3 (−3.5 to +8.3) | +0.8 (−4.5 to +6.3) | −1.2 (−7.3 to +5.0) |
| Big-24 − parent | +11.5 (+2.4 to +20.4) | +6.8 (−1.7 to +15.5) | +5.4 (−4.0 to +15.1) |

**Under the frozen rule.** Big-24 − round 48 is flat against the heuristic and the variant and negative against the helper in all three ancestries (−3.6, −3.9, −1.3). The absolute heuristic score of 50.7% is far from the forecast's 57%. Batch size is not the lever. Under the [milestone 4 branch](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams), the PPO-side levers on this representation are now exhausted. More rounds, a heuristic-heavy opponent mix and a 4× batch all plateau at about 50% against the heuristic. The next discriminating change is representational: capacity or features for policy and value.

**Throughput measured on the way.** Each learner trained 6,144 games in 4,049–4,165 s, three processes in parallel on one RTX 4080 SUPER and 16 threads. That is **5,310–5,460 games/hour per learner** and about 16,100/hour across the three. Time split: collection 47–49%, serialization 12–13%, packing and behavior re-verification 23–24%, optimizer 13–14%, update audit 3–4%. The whole pipeline took 82 min, including evaluation of two checkpoints against three opponents.
