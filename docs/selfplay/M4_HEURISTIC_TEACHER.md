# Milestone 4: an original-heuristic teacher, then unchanged PPO

November 25, 2026 · roadmap [milestone 4, persistent policy errors](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams) · design frozen before the full run

[Localization](M4_POLICY_ERRORS.md) found a policy-wide gap. When P3BS hands its decisions to the original heuristic on the same views, it gains about 13 points, and no single phase qualifies. This study makes one change to P3BS's own recipe, the teacher, and compares it with unchanged PPO.

## Frozen design

- **The change.** From each P3BS final, run a warm start toward the original heuristic's choice. The heuristic decides from the learner's own view, and its choice is used as a one-hot target. The recipe is P3BS's own:
  - a separate AdamW teacher optimizer with the learner configuration;
  - 512 steps of 64 samples, microbatch 8;
  - PPO's optimizer moments verified unchanged.

  The states are 4,096 P3BS-final learner decisions per ancestry, from the critic comparison's training games on 128 training families. They are drawn in a fixed digest order, with every phase included. They are split by episode (one in five episodes for validation), and any state seen in both partitions is dropped.
- **PPO afterwards.** Milestone 3's control schedule exactly: 24 rounds of 64 games, 2 epochs, the historical 32 teams, the same opponent law and rows, and Pikapro. The contract records the warm receipt.
- **Arms.**
  - parent: the P3BS final.
  - control: milestone 3's control final, the same PPO without the teacher change.
  - warm: warm start only, descriptive.
  - candidate: warm start plus PPO.
- **Evaluation.** 32 fresh development families, from the 58 not used by any earlier study, one team each. On the pinned reference, 192 contexts per ancestry against the original heuristic (primary) and 64 per ancestry against the conservative variant (secondary). Both are balanced by sheet mode and side, with all arms on common contexts.
- **Gates.**
  - **Primary, candidate − control.** At least +5 points, a lower 95% bound above 0, two positive ancestries, no ancestry below −5, and candidate above parent.
  - **Secondary, candidate − control against the variant.** At least +2 points, a lower bound above −5, two positive ancestries and no ancestry below −5.
  - **Advancing requires both.** The candidate imitates the primary opponent, so the held-out opponent decides as well.
- **Budget.** Warm starts take about 3 min and PPO about 20 min, three ancestries in parallel. Evaluating 3,072 games takes about 16 min, for about 40 min in total. No final family is played; 26 development families remain unused afterwards.

[Driver](../../scripts/selfplay_m4_teacher.py)

## Calibration

A smoke run covered all three ancestries with 256 states, 8 teacher steps and one 8-game PPO round. Every arm restored and played under its exact lineage contract, including milestone 3's control finals. Eight steps raised agreement with the heuristic on training states from 57.8% to 62.8%. The smoke panel was too small for the crossed interval, which needs at least 8 families.

## Result

**Stop: inconclusive. The point estimate meets the bar, but precision is limited by having three ancestries.** Against the original heuristic on 576 fresh paired development contexts, the candidate scored **54.5%**. That is the first arm in this program above 50% against the heuristic on fresh development families. The matched control scored 49.3%, warm-only 53.0% and the parent 44.8%. [Report](../../tmp/selfplay-m4-teacher-01/evaluation/report.json) (sha256 `78e43a79…`)

| Against the original heuristic (576 pairs) | Mean (points) | 95% crossed interval | Ancestries |
|---|---|---|---|
| **Candidate − control (primary)** | **+5.2** | −7.0 to +17.4 | +6.2, +13.0, −3.6 |
| Candidate − parent | +9.7 | −3.1 to +23.7 | +11.5, +15.1, +2.6 |
| Warm-only − parent | +8.2 | −4.8 to +21.4 | +10.4, +8.9, +5.2 |
| Control − parent | +4.5 | −4.0 to +13.9 | +5.2, +2.1, +6.2 |

Every primary screen passed except the lower bound: gain ≥ +5, two positive ancestries, floor −3.6 ≥ −5, and above parent.

**Against the conservative variant (192 pairs)**, the candidate scored 41.7%, the control 38.5%, warm-only 43.2% and the parent 42.7%. Candidate − control was +3.1 (−18.1 to +22.4), and candidate − parent −1.0. The secondary failed its lower bound. The teacher's gain is specific to the heuristic it imitates; there is no sign of it against the held-out opponent.

**The warm start did what it was designed to do.** Validation agreement with the heuristic rose from 53–60% to 66–73%, and validation cross-entropy fell from 1.50–1.75 to 1.02–1.20. PPO's moments were verified unchanged. Each warm start took 4.7 min, each PPO run 17.8–17.9 min (24 rounds, 48 steps) and the evaluation 16.1 min, for 41.1 min in all. No final family was played.

**Why the interval is so wide.** On these pairs, the context-level half-width would be ±4.5 points and the family-level ±4.2. The crossed interval is ±12.2. It multiplies a three-way ancestry resample by both owner and partner family weights, so the lower bound sits near the worst ancestry, here −3.6. More families shrink only the family part, and only 26 development families remain unused. A 32-family panel is no longer possible, and no development panel available now can bring this bound above 0 unless every ancestry shows the effect. Milestone 3's +5-point bar shares this limit: its ancestries were −1.0, −1.6 and +1.6.

**Under the roadmap.** Two materially different matched changes have now missed the same endpoint, candidate minus matched control with a lower bound above 0: the broader pool in milestone 3 and this teacher. The recovery rule keeps P3BS as the incumbent and parks the line until a new discriminating observation or a changed resource budget.

**What would resolve it.**
- **More independent training lineages.** These would tighten the ancestry term, which dominates the interval. Each new lineage costs a full P3BS-style training history.
- **A changed evidence standard.** For example, treat the three ancestries as fixed and resample contexts and families only. That would be about ±4–5 points, under which this +5.2 would sit near a lower bound of 0.
- **A larger family pool.** Unexposed training-corpus families (about 649 remain) would serve as development panels, since the development split has 98 families in all.

Each of these changes what counts as development evidence, so it is a decision for the project owner.
