# Milestone 4: does model capacity limit imitation of the heuristic? (offline diagnostic)

November 26, 2026 · roadmap [milestone 4](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · follows the flat PPO-side changes ([longer PPO](M4_LONG_PPO.md), [opponent mix](M4_OPPONENT_MIX.md), [4× batch](M4_BIG_BATCH.md), [public baseline](M4_BASELINE_VARIANCE.md)) · plays nothing

The typed policy is small: width 64, one transformer block, 4 heads and a 128-wide feed-forward layer, **517k parameters**. Shao reports 8.7M. Warm-started from P3BS, the stronger-teacher study's 2,048 imitation steps on 16,384 heuristic-labelled states reached 78.9% agreement on training states and 72.5% on validation. That underfits even its own training data. This diagnostic separates capacity from data.

## Part 1: two sizes on the same 16,384 states

Both models train from scratch under the same imitation stage:
- the stronger-teacher study's states, labels and episode split (ancestry 2026103001);
- batch 64, microbatch 8, 2,048 steps;
- AdamW at the learner's settings, with the same seed.

Encodings do not depend on width, so both models see identical inputs. Frozen reading: the larger model must beat the current size by at least 5 points of train agreement and 3 of validation agreement before capacity counts as the limit. [Driver](../../scripts/selfplay_m4_capacity.py)

| Arm | Parameters | Train agreement | Validation agreement | Validation cross-entropy |
|---|---|---|---|---|
| P3BS warm start, width 64 (stronger-teacher study) | 517k | 78.9% | 72.5% | 1.00 |
| From scratch, width 64, 1 block | 517k | 75.8% | **72.8%** | 1.01 |
| From scratch, width 128, 2 blocks, ffn 256 | 1.3M | **87.2%** | 71.9% | 1.02 |

**Capacity buys fit, not generalization.** The larger model gains 11.4 points on its training states and loses 0.9 on validation. It memorizes about 13,000 training states, and validation stays at about 72% for every arm. So capacity does not limit imitation at this data size, and the frozen reading is not met. From scratch, the current size matches the P3BS warm start (72.8% against 72.5%), so the inherited weights add nothing to imitation. [Reports](../../tmp/selfplay-m4-capacity-01/) `scratch-64/metrics.json` (sha256 `e736f7dd…`), `scratch-128/metrics.json` (`7c7ad53f…`)

## Part 2: the same two sizes on 3× the states

The discriminating follow-up uses 49,152 states from the archived large-batch games (teacher-512 PPO on the historical 32 spent teams), labelled and split the same way. Compute stays the same, 2,048 steps, so each state is seen about a third as often. Frozen reading: if the larger model's validation agreement beats the current size by at least 3 points, imitation is limited by data and capacity together, and a larger policy needs more teacher states. If both stay near 72–73%, the limit is in what the policy sees (its features) or in the labels, not size or data.

**Met. With 3× the states, the larger model generalizes better: +4.1 points of validation agreement over the current size.** Imitation is limited by data and capacity together. [Report](../../tmp/selfplay-m4-capacity-03/metrics.json) (sha256 `6beb1d3b…`): 49,152 states from 4,146 games, 10,538 of them in validation.

| Arm (from scratch, 2,048 steps) | Parameters | Train agreement | Validation agreement | Validation cross-entropy |
|---|---|---|---|---|
| Width 64, 1 block | 517k | 78.1% | 77.6% | 0.66 |
| **Width 128, 2 blocks, ffn 256** | 1.3M | 83.3% | **81.7%** | **0.51** |

**What this shows.** On 13,000 training states the larger model memorized. On about 39,000 it holds nearly all of its fit out of sample, with a train–validation gap of 1.6 points against 15.3 before. The current size underfits even here, at 78.1% on training states. The two parts use different state sources: part 1 drew P3BS-visited states on the milestone 3 pool families, and part 2 teacher-512 PPO states on the historical 32 teams. So absolute agreement is not comparable across parts. Only the comparison within each part is.

**Candidate for battle testing.** A width-128, two-block typed policy trained on the larger imitation set, followed by the replicated PPO schedule. The following comparison tests the combined recipe against teacher-512.

**Execution.** One process built the samples once, streaming whole games and encoding as it read (about 1.2 GB peak), then trained both arms in turn. Wall time was about 63 min. An earlier attempt that held every raw actor in memory was stopped with the owner's OK before it wrote anything.

## Battle transfer

November 27, 2026. The new fits reached 81.3–82.0% validation agreement. Each arm completed 1,536 games per ancestry over the same 24 PPO rounds. Evaluation used 384 common contexts per opponent per ancestry on 96 spent families. Across 1,152 pairs the original heuristic score was 48.4% for the wider recipe and 47.8% for teacher-512. The paired difference was +0.6 points (95% −9.8 to +11.3), with gains in one of three ancestries.

The wider recipe changed the conservative-variant score by −1.4 points (95% −12.1 to +9.6) and the independent-helper score by −1.6 points (95% −9.7 to +7.0). All five gates missed. The wide-model comparison took about 110 minutes and finished all 9,216 training and 6,912 evaluation games. The stored game hashes and the decision reproduced in the passive audit. [Frozen plan](../../tmp/m4-goal-capacity-battles-01/plan.json) · [Report](../../tmp/m4-goal-capacity-battles-01/report.json) · [Audit](../../tmp/m4-goal-passive-audit-01.json)
