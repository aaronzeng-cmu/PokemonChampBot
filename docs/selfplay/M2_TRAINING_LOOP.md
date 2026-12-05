# Milestone 2: a repeatable training and evaluation loop

November 25, 2026 · roadmap [milestone 2](BUILD_PLAN.md#2-establish-a-repeatable-training-and-evaluation-loop)

**Pass.** One config-driven entry point (`scripts/selfplay_train_loop.py`) restores a P3BS final checkpoint with its PPO optimizer moments and RNG. It runs PPO rounds on Pikapro with the project's own rollout: collect, store, re-verify behavior, GAE, PPO, update audit, checkpoint. It then evaluates the saved artifact against the original heuristic, scoring draws as half. All three checks pass in all three ancestries:

- **No-update reproduction.** Pikapro reproduces its own frozen-parent round exactly, bit for bit, across reruns. Against the pinned reference, the same 64 scheduled games were byte-identical for ancestries 2 and 3. Ancestry 1 had 63 of 64 identical; the remaining game is the known engine RNG divergence from [milestone 1](M1_PIKAPRO_PARITY.md). Re-verified behavior log-probability and value error was at most 1.4 × 10⁻⁵ (tolerance 5 × 10⁻⁴).
- **Cold restart.** A live checkpoint taken two ticks into a round, restored into fresh models, finished with byte-identical games in every ancestry.
- **Real update.** Every round changed parameters, kept the first-epoch PPO ratio and value checks at exactly 0.0, and passed the existing update audit with finite objectives.

`PikaproReferencePool` (`src/doubles/selfplay/pikapro_env.py`) runs the existing `TacticalPool`, correction sessions, collector, checkpoint recovery and PPO on Pikapro unchanged. Corrected games are replayed for audit on Pikapro. The project's collector produced byte-identical games on both engines in 24 of 24 heuristic games and in a 4-game regression test. [Benchmark reports](../../tmp/selfplay-m2-loop-01/) · [Loop](../../scripts/selfplay_train_loop.py)

## Measured cost (P3BS round size, Pikapro, one process)

| Stage, per 64-game PPO round | Seconds (6 rounds) |
|---|---|
| Collection (both sides, neural inference, about 920 decisions) | 15.7–20.2 |
| Serialization | 3.8–4.6 |
| Store, re-read and behavior re-verification | 7.4–9.7 |
| PPO optimizer (2 epochs, about 465 samples) | 3.7–4.4 |
| Update audit | 1.0–1.2 |
| **Round wall time** | **32.9–41.3 (mean 36.5)** |

That comes to about **6,300 trained games per hour** and 50–60 decisions per second in collection. Evaluation runs at about 0.28 s per game (64 games in 16–21 s). Peak RSS was 2.47 GB and peak GPU allocation 227 MB. Collection on the pinned reference takes about the same time (15.0–16.2 s per round), so the engine is not the bottleneck. Python orchestration, view projection and inference dominate.

## Forecast for milestone 3

P3BS trained 1,536 games per ancestry and arm (24 rounds of 64). Matched control and candidate arms on three ancestries need 6 × 24 rounds × 36.5 s ≈ **88 min** in one process, or about **44 min** with the two arms in parallel processes. Evaluating parent, control and candidate against the heuristic on N fresh contexts per ancestry costs 3 × 3N × 0.28 s: **8 min at N = 192** and 16 min at N = 384. With setup and a passive audit of about 10 minutes, the sequential total is about 106–114 min, inside the two-hour limit. The parallel-arm total is about 62–70 min.

The development split holds 154 teams in 98 families; the historical pool uses 8 of them. Evaluating on fresh development families instead of the same 8 is the main precision lever, because the crossed-family interval is limited by the number of families more than the number of games.

## Reproduce

```powershell
python scripts/selfplay_train_loop.py --config tmp/selfplay-m2-loop-01/bench-2026103001.json --out tmp/<fresh-dir>
```

Config keys: `ancestry`, `engine` (`pikapro` or `reference`), `rounds`, `games_per_round`, `epochs`, `evaluation_games`, `check_no_update`, `check_restart`. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8`. One ancestry with two rounds and all checks takes about 3–3.5 minutes. [Tests](../../tests/selfplay/test_pikapro_env.py)
