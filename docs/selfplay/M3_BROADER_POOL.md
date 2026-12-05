# Milestone 3: does broader training win battles?

November 25, 2026 · roadmap [milestone 3](BUILD_PLAN.md#3-test-whether-broader-training-wins-battles) · design frozen before any training

## Frozen design

- **Question.** Starting from the same P3BS final, does PPO on a nested 128-family training pool beat PPO on the historical 32-team pool in whole battles?
- **Arms (per ancestry, all three).** *Parent*: the P3BS final, frozen. *Control*: P3BS final plus 24 PPO rounds of 64 games on the historical 32 teams. *Candidate*: the same on 128 families, made up of the 32 historical teams plus one team from each of 96 further training-corpus families, chosen by a fixed digest ordering. Both arms start from the same optimizer moments and RNG and run 2 epochs per round, with identical round and game counts. Every 64-game round uses the same opponent sequence (40 self, 12 original heuristic, 4 against each P3BS prior). Mode and learner side follow the same index law, with closed and open sheets alternating and sides alternating every two rows. The owner family's team always sits on the learner's side. Training runs on Pikapro ([milestone 1](M1_PIKAPRO_PARITY.md), [milestone 2](M2_TRAINING_LOOP.md)).
- **Evaluation.** 32 fresh development families, none of the 8 used in P3BZ–P3CD, one team each. Each ancestry gets 192 contexts balanced by sheet mode and side, and parent, control and candidate all play the same contexts against the original heuristic on the **pinned reference** engine. The 55 final families are untouched.
- **Primary and gates.** The primary contrast is candidate minus control, with a crossed-family and ancestry 95% interval over 576 pairs. Advance requires **+5 points**, a lower 95% bound above 0, at least two positive ancestries, no ancestry below −5, and candidate above the frozen parent. If the primary passes, a secondary runs 64 contexts per ancestry against the conservative tactical opponent, requiring +2, a lower bound above −5, two positive ancestries and a −5 floor.
- **Budget.** Measured in milestone 2: 6 arm-ancestries × 24 rounds × about 36.5 s, run two arms in parallel, plus about 8–10 min of evaluation. That is about 60–70 min in total, within the two-hour limit.

Basis: `tmp/selfplay-m3-pools-01/basis/run-manifest.json` (sha256 `fe68c5fb76cecb73bcca194d3eb9eba8000c3b2894ddd7014b8fa6abbbf2052a`). The rows sha256 is `5b718707…`. [Driver](../../scripts/selfplay_m3_pools.py)

## Execution notes

Two launches stopped in round 0 on states the historical 32 teams never reached. Both partial runs are kept as evidence (`runs-aborted-01`, `runs-aborted-02`), and neither change touches the frozen design or rows.

- **Freeze status spelling.** A candidate-pool game froze a Pokémon. Pikapro's state spells this `Freeze(turns=3)`, which the adapter's state-status mapping did not cover. Every turn-counted status form now maps to its Showdown code. A lockstep sweep of 120 games across the 96 new families then gave 114 games identical through the end, 6 engine divergences and 0 adapter mismatches.
- **Typeless `???` type.** A candidate-pool creature became typeless (Showdown's `???`, for example after Burn Up). The frozen P3BS feature encoder has no code for it and would crash on either engine. The encoder file is bound by the accepted P3BS asset contract, so the driver maps `???` to code 0 in each loaded model's in-memory codec instead. Code 0 is the existing no-type padding, since real types are 1–20. Re-encoding 209 real actors gave identical encodings, so frozen behavior is unchanged wherever it previously encoded. The original encoder is archived at `tmp/selfplay-m3-pools-01/pre-patch-sources/`.

## Result

**Stop: no detectable gain from the broader pool.** Against the original heuristic on 576 fresh paired development contexts (32 families, pinned reference), the candidate scored **44.44%** and the control **44.79%**. The primary contrast was **−0.35 points** (crossed-family and ancestry 95% interval **−9.28 to +9.05**), with ancestries at −1.04, −1.56 and +1.56. Only the ancestry-floor and over-parent screens passed, so the secondary stayed closed. Both PPO continuations sat slightly above the frozen parent's **42.36%**: candidate +2.08 (−6.48 to +10.61) and control +2.43 (−6.47 to +11.11). Neither interval excludes zero. [Report](../../tmp/selfplay-m3-pools-01/evaluation-02/report.json) (sha256 `4b8736f7…`)

**Precision.** The ±9-point half-width comes mainly from the family count. Using all 90 unused development families would shrink it to about ±5.4 points (scaling with √32/90). That still could not resolve the +5-point bar from a point estimate near zero. Per the roadmap's miss branch, the result is closed as flat, P3BS stays the incumbent, and work moves to [milestone 4's diagnostic branch](BUILD_PLAN.md#4-develop-a-policy-that-generalizes-across-opponents-and-teams), starting with value estimates.

**Execution.** The six arm trainings took 16.4–17.9 min each, run two at a time, for 54 min of wall time. 1,536 games and 48 PPO steps were added per arm-ancestry. Evaluation took 8.5 min for 1,728 games. The first evaluation attempt stopped at storage because the writer caps a chunk at 64 games; it was rerun in 32-game chunks from the same checkpoints and is kept as `evaluation/`. The logical total was about 65 minutes. No final family was used.
