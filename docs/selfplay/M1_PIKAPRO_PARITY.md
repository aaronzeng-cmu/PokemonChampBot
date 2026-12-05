# Milestone 1: the frozen player on Pikapro

November 25, 2026 · roadmap [milestone 1](BUILD_PLAN.md#1-run-the-frozen-player-on-both-engines)

**Pass for training use in both sheet modes.** The P3BS actor runs on Pikapro 0.2.0 through a semantic adapter. Each player sees exactly the view it gets on the pinned reference engine, can issue the same commands, and receives the same parent probabilities and rewards. No privacy or legality mismatch was found. In 13 of 200 random-policy games (6.5%) the two engines' RNG streams separated, mostly right after a pivot switch-in, and one showed a spread-move protocol difference. Re-rolling the minimized case under 200 seeds gave identical damage distributions on both engines. So these are RNG-consumption and presentation differences between the two Showdown bases (Pikapro `5b88c47`, ours `aa6d5f0`), not damage-formula errors. Per the roadmap, a matchup that needs the reference's exact trajectory stays on the pinned reference. Confirmation (milestone 6) defaults to the reference. [Receipt](../../tmp/selfplay-m1-parity-01/final-01/receipt.json)

## How it works

`PikaproGame` (`src/doubles/selfplay/pikapro_env.py`) wraps one `pikapro.Battle`. `scripts/pikapro_view_bridge.js` builds each player's observation and decision request from Pikapro's raw `|split|` protocol log, its Showdown request JSON and its open team sheets. It uses the project's own knowledge journal and request codec, so the views go through the same `Projector` as the reference. Chosen joint codes become Showdown choice strings through the project's own command codec. Revision counting and the preview flag mirror `ReferenceBattle`. The pinned engine supplies only the Dex, sheet unpacking and target geometry.

Six translation rules were needed, each confirmed against the reference:

- Own-side status comes from the request's condition. Pikapro's state spells statuses differently (`SleepTurns(n)`, `Sleep(turns=n)`, `Freeze(turns=n)`, `Paralysis`); the state fallback maps every form. The freeze form surfaced during milestone 3.
- A fainted member is `fnt` only after Showdown's `checkFainted` has run while it holds its slot. That happens when the action queue empties, never at a mid-turn interrupt or after the battle ends. Until then it keeps its pre-faint status, and once replaced it shows none.
- Pikapro's unset switch flag is the string `'None'`.
- Open-sheet genders come from the public `|poke|` lines. Pikapro 0.2.0's `open_team_sheets()` prints a gender that disagrees with its own battle for unfixed-gender sets. This is an upstream inconsistency.
- In a corrected request after a hidden disable, Showdown adds `disabledSource: ""` to the newly disabled move only. Pikapro omits the key.
- At the end of a battle the live state, not the last request, supplies the final status.

## Evidence (final receipt)

| Check | Result |
|---|---|
| Lockstep random games (100 closed, 100 open) | 187 identical in every view through the end; 13 engine divergences, matching up to the divergence |
| Raw views compared | 5,634 identical, covering 400 preview, 3,476 move, 639 replacement, 101 pivot, 644 wait and 374 terminal views |
| Rosters and terminal rewards | identical in every game |
| Legal menus | 4,616 decisions: Pikapro's `legal_choices` never contains a choice outside our menu. Ours adds targets at fainted or empty positions in 927; all 383 such choices submitted on forks were accepted. Double switches never differ. |
| Privacy | 48 variant pairs (different hidden stat points, or a different unrevealed back line), 377 boundaries with an unchanged protocol stream: **0** view changes |
| Rejected/held command | Archived Imprison fixture: same rejected player and boundary, identical corrected request and views, held choice committed once |
| Parent vs heuristic | All 3 P3BS checkpoints × both sheet modes: identical views at every boundary, parent log-probability difference **0.0**, identical rewards, complete on Pikapro |

Engine divergences by kind: 7 right after a pivot switch-in (U-turn, Flip Turn, Parting Shot), 4 other damage rolls, 1 crit roll, and 1 spread Make It Rain target line. [Minimized replay and re-roll](../research/pikapro_damage_divergence.py) · [Protocol lockstep](../research/pikapro_lockstep.py)

## Reproduce

From the repo root in the `PokemonChampBot` environment, with the Pikapro 0.2.0 wheel under `tmp/vgc-reset-research-20261125/package` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`:

```powershell
python scripts/selfplay_pikapro_parity.py --out tmp/<fresh-dir> --lockstep 200 --extras 8 --privacy 24
python -m pytest tests/selfplay/test_pikapro_env.py -q
```

The run takes about 64 s. [Runner](../../scripts/selfplay_pikapro_parity.py) · [Adapter](../../src/doubles/selfplay/pikapro_env.py) · [View bridge](../../scripts/pikapro_view_bridge.js) · [Tests](../../tests/selfplay/test_pikapro_env.py)

## Next

Milestone 2 builds the training and evaluation loop. The adapter currently resends the whole raw log on every decision. Make that incremental before timing collection throughput.
