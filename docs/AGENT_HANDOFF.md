# Agent handoff — PokemonChampBot

**Last updated:** 2026-08-20  
**Branch / tip:** `main` @ `d111f05` (and follow-on docs commits)  
**Env:** conda `PokemonChampBot` (Python 3.11) — see `.cursor/rules/python-environment.mdc`

This note is for the next coding agent. Prefer this file + [README.md](../README.md) over older chat summaries.

---

## What this project is

Automated **Pokémon Champions** Gen 9 VGC doubles agent (Reg M-A focus). Two halves share one model I/O contract:

| Half | Status | Role |
|------|--------|------|
| Training / Showdown sim | Stable baseline | BC Transformer + Maskable PPO; `(39, 24)` state tensor + 214-dim doubles legality mask |
| Live CV bridge | Active — playable, still hardening | ADB → frames → OCR/sprites → `LiveBattleTracker` → BC policy → calibrated taps |

The live model does **not** consume raw pixels. It needs a structured battle state + mask, same as training.

---

## Where to start (live CV)

Primary entrypoint:

```bash
conda activate PokemonChampBot
cd /c/Projects/Fun/PokemonChampBot   # or your clone root

# Observe only
python -m src.cv_bridge.shadow_loop --format doubles --team teams/champions_live_team.json

# Live deploy with model
python -m src.cv_bridge.shadow_loop \
  --format doubles --live \
  --team teams/champions_live_team.json \
  --model models/bc_transformer_latest.pt \
  --deploy --max-battles 5 \
  --poll 0.15
```

| Artifact | Path |
|----------|------|
| UI tap / ROI coords | `src/cv_bridge/ui_coordinates.json` |
| Live team profile | `teams/champions_live_team.json` |
| Shadow screenshots | `logs/cv_bridge/shadow/` |
| Deploy sessions | `logs/deploy/session_*/` (`battle_log.jsonl`, `model_context.jsonl`, screenshots) |
| Manual debug capture | hotkey `c` → `logs/cv_bridge/shadow/manual/` |

---

## CV bridge — key modules

| Module | Responsibility |
|--------|----------------|
| `emulator_bridge.py` | ADB screencap / tap |
| `perception.py` | Screen state machine + OCR crops |
| `battle_log_parser.py` | Champions battle-log text → typed events |
| `state_tracker.py` | `LiveBattleTracker` — merges perception + log into model state |
| `bc_policy.py` | Load BC checkpoint; pick `(ca0, ca1)` under mask |
| `action_executor.py` | Plan tap sequences (moves, targets, force-switch, position L/R) |
| `shadow_loop.py` | Main loop: observe / decide / execute / deploy logging |
| `deploy_session.py` | Per-session / per-battle log layout |
| `species_classifier/` | CNN + closed-set sprite matching |
| `doubles/data/log_action_mask.py` | Log-state legality masks (incl. force-switch) |

Shared training / encoding lives under `src/core/` and `src/doubles/` (not the outdated paths in older architecture notes).

---

## Recent live fixes (milestone `d111f05`)

Landed from real shadow/deploy battles:

1. **Protect fail** — parse `"But it failed!"` / subject-specific fail lines; pending-protect queue resets `protect_counter`.
2. **Weather end** — `"The snow stopped."` (and OCR variants) clears weather.
3. **OCR phrase fixes** — e.g. `felll`→`fell!`, `pover`→`power`, Flash Fire power line, berry “lessened the damage”.
4. **Enemy species sticky** — preview-closed-set sprite read can override same-HP wrong species (e.g. froslass vs garchomp).
5. **Empty ally HP bar** — bar absent → fainted / inactive / hp 0.
6. **Sole survivor** — `needs_force_switch()` only if a legal bench replacement exists; endgame one-mon-left is a normal turn, not force-switch.
7. **Dual force-switch** — after simultaneous double faint, first send-in uses **Position left/right**, not **Switch in** (which was tapping Cancel).

Relevant tests: `tests/test_log_parser.py`, `tests/test_state_tracker_log.py`, `tests/test_model_alignment.py`, dual-force cases in `tests/test_shadow_loop.py` / `tests/test_action_executor_switch.py`.

---

## Known gaps / next work

| Priority | Issue |
|----------|--------|
| Medium | Win/loss OCR garble (`You defeated…`, `You lost to…`) — may still resolve via other outcome signals |
| Medium | Effectiveness lines OCR (`Its extremely effective…`) often unparsed |
| Low | Skill Swap (and similar) target lines — explicitly deferred |
| Low | Some `tests/test_shadow_loop.py` failures around `_maybe_save_screenshot` mocks (test infra, not live runtime) |
| Low | 2 popup-flip coordinate assertions in `test_action_executor_switch.py` may disagree with current `ui_coordinates.json` |
| Ongoing | Long multi-battle reliability; rare popups; mega/edge UI |

**Suggested next validation:** 5–10 battle `--deploy` run; spot-check `model_context.jsonl` vs screenshots for species + mask on mid/late turns.

---

## Training / sim (stable)

```bash
python scripts/run_tests.py
python scripts/smoke_connect.py          # needs local Showdown — see setup_showdown.md
python -m src.training.train_curriculum --stage 1   # if using curriculum entrypoint in this tree
```

- Opponent pool: `teams/opponents/` via `scripts/fetch_opponent_teams.py`
- Meta: `teams/meta/`, `data/meta/`
- Action space notes: [action_output_space.md](action_output_space.md)
- Preview / mega training notes: [teampreview.md](teampreview.md), [mega_evolution.md](mega_evolution.md)

Checkpoints under `models/` (large; may not all be on remote). Prefer `models/bc_transformer_latest.pt` for doubles live.

---

## Agent conventions

1. Always `conda activate PokemonChampBot` before Python (not other global envs).
2. Do not commit secrets (`.env`), huge log dumps, or `*.bak` team backups unless asked.
3. Commit only when the user asks; push only when asked.
4. Prefer fixing live bugs from `logs/cv_bridge/shadow/` and `logs/deploy/` evidence over speculative refactors.
5. Architecture layout: `src/core` (shared), `src/doubles`, `src/singles`, `src/cv_bridge`. Older docs that say `src/data/` or only `archive/rl/` are historical — see [architecture_map.md](architecture_map.md).

---

## Do not ship

- `teams/champions_live_team.json.bak` — local backup only
- Raw `logs/` session dumps unless specifically requested for a bug report
