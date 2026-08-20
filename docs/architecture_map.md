# Architecture Map

Maps active packages to pipelines. Prefer this + [AGENT_HANDOFF.md](AGENT_HANDOFF.md) over archived path names.

**Layout (post monorepo merge):** `src/core/` (shared), `src/doubles/`, `src/singles/`, `src/cv_bridge/`. Older notes that cite `src/data/` or `src/model/` alone are obsolete.

---

## Live CV bridge (Champions client → model → taps)

| Module | Role |
|--------|------|
| `src/cv_bridge/emulator_bridge.py` | ADB screencap / tap |
| `src/cv_bridge/perception.py` | UI state + OCR / sprite crops |
| `src/cv_bridge/battle_log_parser.py` | Battle-log text → events |
| `src/cv_bridge/state_tracker.py` | Live battle state for encoding / masks |
| `src/cv_bridge/bc_policy.py` | BC checkpoint inference |
| `src/cv_bridge/action_executor.py` | Tap recipes (moves, targets, force-switch, position L/R) |
| `src/cv_bridge/shadow_loop.py` | Main observe / decide / execute loop |
| `src/cv_bridge/deploy_session.py` | Session + per-battle logs |
| `src/cv_bridge/species_classifier/` | Species CNN / closed-set matching |
| `src/cv_bridge/ui_coordinates.json` | Calibrated ROIs and tap offsets |

Data flow:

```
LDPlayer/ADB → frame → perception → tracker (+ log parser)
                 → (39,24) tensor + 214-dim mask → BC → (ca0, ca1)
                 → action_executor taps → ADB
```

Entrypoint: `python -m src.cv_bridge.shadow_loop …` (see README / handoff).

---

## Active: Transformer Behavior Cloning (doubles)

| Script / Module | Role |
|-----------------|------|
| `scripts/scrape_replays.py` | Download Showdown replay logs |
| `scripts/parse_replays.py` | Parse logs → BC dataset |
| `scripts/train_bc.py` | Supervised training → `models/bc_transformer_latest.pt` |
| `scripts/evaluate_model.py` | Eval vs baselines |
| `src/core/data/` / `src/doubles/data/` | Log tracker, tokenizer, masks, codecs |
| `src/core/model/` / `src/doubles/model/` | BC / transformer nets |
| `src/doubles/players/` | poke-env players (BC, random, max-damage) |
| `src/doubles/battle/canonical_inference.py` | Live/training-aligned inference |

Joint doubles action space: see [action_output_space.md](action_output_space.md). Live masks also use `src/doubles/data/log_action_mask.py`.

---

## Shared: Team Preview (Turn 0) + Knowledge

| Module | Role |
|--------|------|
| `src/core/planning/` / `src/doubles/planning/` | Macro / belief / meta |
| `src/core/teams/` | Team helpers |
| Docs | [teampreview.md](teampreview.md), [mega_evolution.md](mega_evolution.md) |

---

## Singles (BSS)

Parallel tree under `src/singles/` (battle, RL, evaluation, teams). Checkpoints: `models/singles_bc_transformer_latest.pt`, Maskable PPO singles zips.

---

## RL curriculum (Maskable PPO)

Active training entrypoints live under `src/doubles/rl/`, `src/singles/rl/`, and related `scripts/` / `src/training` if present. Stage zips: `models/maskable_ppo_stage*.zip`, `maskable_ppo_vgc_latest.zip`.

Some older RL/ISMCTS code remains under `archive/` for reference only — see [archive/README.md](../archive/README.md).

---

## Evaluation baselines

| Script / Module | Role |
|-----------------|------|
| `scripts/smoke_connect.py` | One-battle Showdown connectivity |
| `src/doubles/players/max_damage_player.py` | Greedy damage baseline |
| `src/doubles/players/vgc_random_player.py` | Random legal moves |
| `src/doubles/evaluation/` | Gauntlet / eval runners |

---

## Data flow (BC)

```
scrape_replays → data/raw_logs/*.log
parse_replays  → data/processed/bc_dataset.pt
train_bc       → models/bc_transformer_latest.pt
evaluate_model → logs/eval/…
live shadow    → logs/cv_bridge/shadow/ + logs/deploy/session_*/
```

Turn 0: preview / macro bring-4. Turn 1+: BC masked `(ca0, ca1)` (or combo index in older training paths).
