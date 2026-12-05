# P3CD bounded actor-visible search

November 24, 2026 · America/New_York · design frozen before any P3CD game · result November 25, 2026

**Stop: search did not improve whole battles.** Against the original heuristic in 864 fresh paired open-sheet development contexts, one 4-world search decision per battle scored **46.53%** versus **48.15%** for the frozen P3BS parent. The paired change was **−1.62 percentage points** (crossed-family and ancestry 95% interval **−7.69 to +4.66**), with ancestries at −0.35, 0.00 and −4.51. Search changed the action in 687 battles, improving 93 outcomes and worsening 107. By scheduled request the gains were +0.3, −0.3 and −4.9 points. Search took 0.70 s at p50 and 1.15 s at p95 per battle, within the 1.5 s gate, and all 27,240 search cells resolved. The score, lower-bound and positive-ancestry gates failed, so the second-opponent comparison stayed closed. All 55 final families remain sealed. [Closure summary](../../tmp/selfplay-p3cd-closure-01/summary.json)

## Execution and closure

Two runs stopped at integrity checks, and both are preserved:

- **Play-01** stopped after 24 s at the cold-restore check. Games, menus, values and decisions matched calibration, but the trusted-snapshot digest included Showdown's wall-clock `|t:|` log stamps. The digest now masks those stamps, and calibration was rerun as calibration-02 (110 s, clean).
- **Play-02** reproduced all cold signatures and stored all 1,728 primary games and 862 searches with their snapshots (two battles ended before their scheduled request). It then failed in the summary step: the shared P3CC report assumed a dict-shaped menu and closed-sheet strata.

Replaying would have pushed the combined experiment past two hours. Following the P3BW precedent, a passive closure instead verified the plan, the clean summary-stage failure and the calibration lineage. It confirmed that only the three repaired report and CLI files changed, with the failed run's sources archived, and that the search and world-bridge code was byte-identical. It then rebuilt every cold and primary panel, **repeated all 862 stored searches** from their saved snapshots in 769 s, and computed the corrected open-sheet report. No games were replayed. [Closure](../../tmp/selfplay-p3cd-closure-01/run-manifest.json) · [Failed-run sources](../../tmp/selfplay-p3cd-design-01/study-sources-02/SHA256SUMS)

## What this says

Bounded one-turn search over actor-visible worlds, scored by the P3BS critic, does not beat the P3BS policy's own draw. It changed most scheduled actions and moved results in both directions about equally. At training roots it had looked like the reranking heads, about +4 points per root with wide intervals, and a perfect-information version reached only +7.8. The one-turn critic leaf seems to be the binding limit. The critic does not separate good from bad joint actions well enough to beat the policy's own sample. Deeper search (multi-turn rollouts to the end) would test that directly, at roughly 100× the cost per decision. Otherwise the critic itself needs to improve before search can help.

## Question

Does one bounded simultaneous-action search decision per battle, using only information the acting player has, improve whole-battle outcomes over the frozen P3BS policy? P3CC closed root-label reranking: held-out root gains did not transfer to battles. P3CD replaces the learned reranker with search at the decision itself. [P3CC result](P3CC_SCHEDULED_SINGLE_OVERRIDE.md)

## Feasibility (step 1)

The reference engine is Pokémon Showdown. Its trusted snapshot is the full `Battle.toJSON()` plus per-player knowledge journals, team sheets and rosters. A new world bridge (`scripts/selfplay_world_bridge.js`) builds a world from a snapshot. It replaces everything the searcher cannot see, and leaves the existing reference bridge unchanged.

- **Scope: open team sheets only.** With an open sheet, the searcher already sees every opposing species, item, ability, move and nature. Each world resamples the opposing **stat points**, the opposing **unrevealed back line** (from unrevealed sheet members), and the **simulator RNG**. Opposing HP follows the searcher's observed fractions. Stats are recomputed by the engine's own `spreadModify`. The opponent's roster records, exact-HP knowledge and request are rebuilt from the world, and the searcher's own request and knowledge stay exact. Closed-sheet battles would also need move, item and ability priors and are out of scope.
- **Point prior.** Stat-point allocations from training teams only, matched by species, then nature boost, then any. Both families in the context are left out.
- **Checks.** An identity world, whose sampled values equal the truth, reproduces both players' views byte-for-byte on a live training game. A test locks this in. Sampled worlds leave the searcher's view unchanged and give the opponent a valid menu. A world opens in about 4 ms.

## Calibration on training families (step 1, zero new games)

Each of the 72 open-sheet P3CA training roots was replayed from its sealed archived game. The search scored the root's P3CA candidate menu, with the sampled parent action first. Each candidate faced the opponent's frozen-heuristic reply (weight 0.6) and its most plausible distinct alternative (0.4) in every world. Each cell resolved to the searcher's next decision (critic value) or the battle's end (exact score). Search choices were scored with each root's sealed terminal labels. [Calibration report](../../tmp/selfplay-p3cd-design-01/calibration-02.json) · [Script](../../tmp/selfplay-p3cd-design-01/calibrate_roots.py)

| Worlds | Margin 0 gain per root (95% interval) | Overrides | Seconds per decision, p50 / p95 |
|---|---|---|---|
| 2 | +5.6 (−12.0 to +21.5) | 65 / 72 | 0.27 / 0.53 |
| 4 | +4.2 (−15.1 to +21.5) | 65 / 72 | 0.59 / 0.91 |
| 8 | +5.0 (−13.1 to +21.5) | 64 / 72 | 1.14 / 1.63 |
| True state, 1 world (ceiling) | +7.8 (−9.9 to +23.8) | 64 / 72 | — |

Hindsight best was +22.2 per root. Margins of 0.02 and 0.05 cut overrides to 7–17 and gains to +1.4 to +2.6. All 4,576 cells at 8 worlds resolved, none rejected. Root gains resemble the reranking heads' and carry wide uncertainty. Even perfect information adds little to a one-turn critic search. P3CD still runs the battle test the milestone calls for.

## Frozen design

- **Rule (`p3cd-scheduled-actor-visible-search-v1`).** **4 worlds, margin 0.** Override only when a scored candidate beats the scored parent. The parent's sampled action is the fallback and wins ties. The search runs once per battle, at the learner's scheduled move request (`override_ordinal = index mod 3`), in the value arm only. Both arms share preview, menu and scheduled decision. Every other learner action is the parent's draw.
- **Primary.** 864 fresh paired development contexts against the original heuristic, all open-sheet: 288 per ancestry, balanced by ordinal and learner side. Gates: +5 points, a crossed-family and ancestry 95% lower bound above 0, two positive ancestries, a −5 floor and 32 changed contexts. **The latency gate is p95 per-battle search time ≤ 1.5 s.** The earlier 50 ms per-battle threshold was sized for one scorer call and cannot accommodate any search; 1.5 s is the frozen 4-world budget (0.91 s p95) plus headroom. Records also cover change rate, added time and cell outcomes.
- **Conditional secondary.** Only if the primary passes: 192 open-sheet pairs against the conservative tactical opponent, with P3CB's secondary gates and the same latency gate.
- **Bounds.** v3 calibration (training families, both opponents, held-choice fixture, ordinary-sampler parity, three cold contexts per ancestry) → v3 play (must reproduce cold signatures) → passive audit. The audit repeats **every stored search** from its saved trusted snapshot. The forecast is brought back before launch if above two hours. The 55 final families stay sealed.

## Reproduction

Source `tmp/selfplay-p3ca-held-repair-01/launch-env.sh` in Git Bash, then run `scripts/selfplay_joint_search_study.py` with `prepare-calibration`, `prepare-play --calibration <result>`, `run --plan <basis> --sha256 <hash>` and `audit --play <dir> --out <dir>`. [Search](../../src/doubles/selfplay/actor_search.py) · [Study](../../src/doubles/selfplay/joint_search_study.py) · [Tests](../../tests/selfplay/test_joint_search_study.py) · [Test receipt](../../tmp/selfplay-p3cd-design-01/tests-02.xml)
