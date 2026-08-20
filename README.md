# PokemonChampBot

Automated agent for **Pokémon Champions** Gen 9 VGC doubles (**Reg M-A** format). The project has two main halves:

1. **Training & simulation** — behavioral cloning (BC) and reinforcement learning on battle logs and [poke-env](https://github.com/hsahovic/poke-env) / [Pokémon Showdown](https://github.com/smogon/pokemon-showdown) simulations.
2. **Live CV bridge** — reads a real Champions client (Android emulator via ADB), tracks battle state from OCR and sprites, and executes model actions through a calibrated tap pipeline.

The production model is a **BC Transformer** (with optional Maskable PPO pre-training) that consumes a structured battle-state tensor and legality mask—not raw pixels.

### Current status (2026-08)

| Area | Status |
|------|--------|
| Training / Showdown sim | Stable — tensor parity, Reg M-A/M-B masks, BC + PPO checkpoints under `models/` |
| Live CV bridge (doubles) | **Playable end-to-end** on LDPlayer; active hardening from real battle logs |
| Recent live milestone | Protect-fail / weather / Flash Fire / berry OCR; enemy sprite sticky fix; sole-survivor masks; dual force-switch **Position** taps (`d111f05`) |

**Incoming agents:** read [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md) first (run commands, key modules, known gaps). Architecture map: [docs/architecture_map.md](docs/architecture_map.md).

---

## Quick start

### Environment

```bash
conda env create -f environment.yml   # first time
conda activate PokemonChampBot
pip install -r requirements.txt
```

Python **3.11**, env name **`PokemonChampBot`**. Cursor rules in `.cursor/rules/python-environment.mdc` point agents at this env.

### GPU (optional, recommended for training)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.cuda.is_available())"
```

### Local Showdown server (training & offline eval)

See [setup_showdown.md](setup_showdown.md). Training simulates battles against poke-env players on a local Showdown instance.

```bash
python scripts/run_tests.py          # offline unit tests
python scripts/smoke_connect.py      # needs Showdown
```

---

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│ Showdown / logs │ ──► │ State encoder    │ ──► │ BC Transformer  │
│ (training)      │     │ + legality mask  │     │ → (ca0, ca1)    │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
┌─────────────────┐     ┌──────────────────┐              │
│ LDPlayer + ADB  │ ──► │ CV bridge        │ ─────────────┘
│ (live client)   │     │ perception →     │   shadow_loop /
└─────────────────┘     │ tracker → taps   │   deploy session
                        └──────────────────┘
```

| Path | Purpose |
|------|---------|
| `src/core/` | Shared state encoding, log tracker, BC model, planning, teams |
| `src/doubles/` | VGC doubles action space, masks, eval, poke-env players, RL |
| `src/singles/` | BSS singles variant |
| `src/cv_bridge/` | ADB bridge, OCR perception, live tracker, action executor, species CNN |
| `teams/` | Agent teams, opponent pool, meta dex JSON |
| `scripts/` | Training, eval, team fetch, smoke tests |
| `models/` | Checkpoints (large; may not all be on remote) |
| `docs/` | Architecture, action space, preview/mega notes, **agent handoff** |

---

## Live play (CV bridge)

Runs against **Pokémon Champions** on an Android emulator (tested with LDPlayer). Maps UI coordinates in `src/cv_bridge/ui_coordinates.json`.

### Shadow mode (observe only)

```bash
conda activate PokemonChampBot
python -m src.cv_bridge.shadow_loop --format doubles --team teams/champions_live_team.json
```

### Live play with model

```bash
python -m src.cv_bridge.shadow_loop \
  --format doubles --live \
  --team teams/champions_live_team.json \
  --model models/bc_transformer_latest.pt \
  --deploy --max-battles 5 \
  --poll 0.15
```

- **`--deploy`** — structured session logs under `logs/deploy/session_*/` (per-battle screenshots, `battle_log.jsonl`, `model_context.jsonl`).
- **Hotkey `c`** — manual debug capture → `logs/cv_bridge/shadow/manual/`.
- Auto screenshots (default ~1 Hz) → `logs/cv_bridge/shadow/` (pruned; stopping after `--max-battles` is expected, not a capture bug).
- Dual simultaneous faint: first replacement taps **Position left/right**, not Switch in — see handoff doc.

### Calibrating coordinates

```bash
python -m src.cv_bridge.emulator_bridge          # save frames → logs/cv_bridge/screenshots/
python -m src.cv_bridge.tools.annotate_regions   # draw perception ROIs
python -m src.cv_bridge.tools.annotate_actions     # record tap recipes
```

Team profiles for the tracker: parse your paste with `python -m src.cv_bridge.team_init`.

---

## Training

### Opponent team pool

Your team: `teams/reg_ma_team.txt`. Opponents sample from `teams/opponents/` (downloaded meta teams):

```bash
python scripts/fetch_opponent_teams.py --target 50
# Fallback: --source smogon
```

Sources: [VGCPastes Repository](https://docs.google.com/spreadsheets/d/1axlwmzPA49rYkqXh7zHvAtSP-TKbM0ijGYBPRflLSWw/edit) (default), Smogon forum threads.

### Curriculum RL (Maskable PPO)

```bash
python -m src.training.train_curriculum --stage 1
python -m src.training.train_curriculum --stage 2
python -m src.training.train_curriculum --stage 3
tensorboard --logdir logs/tensorboard
```

Stages: random → MaxDamage → self-play. Config: [config/settings.py](config/settings.py).

### BC Transformer

Battle-log imitation uses the same `(39, 24)` trajectory tensor and 214-dim doubles mask as live inference. See `docs/action_output_space.md` and `src/doubles/battle/canonical_inference.py`.

---

## Meta & team data

| Asset | Source / notes |
|-------|----------------|
| `teams/meta/dex_reg_ma.json`, `dex_reg_mb.json` | Derived from Showdown dex / format data via poke-env |
| `teams/meta/pikalytics_reg_ma.json` | Usage stats from [Pikalytics](https://pikalytics.com/) (Reg M-A) |
| `teams/opponents/*.txt` | Showdown paste teams from VGCPastes / Smogon |
| `data/meta/` | Cached meta databases for imputation & preview |

Species/menu sprites for CV matching: `src/cv_bridge/assets/pokemon_icons/` (downloaded via `python -m src.cv_bridge.tools.download_icons` from [Bulbagarden Archives](https://archives.bulbagarden.net/) Champions menu sprite categories).

---

## Configuration & secrets

- **DeepSeek API** (optional hybrid macro): copy `.env.example` → `.env`, set `DEEPSEEK_API_KEY`. Never commit `.env`.
- **Emulator ADB**: LDPlayer path auto-detected on Windows; override in bridge args if needed.

---

## Tests

```bash
conda activate PokemonChampBot
python scripts/run_tests.py
# or
python -m pytest tests/ -q
```

CV-focused: `tests/test_log_parser.py`, `tests/test_state_tracker_log.py`, `tests/test_model_alignment.py`, `tests/test_ability_popup_perception.py`, `tests/test_shadow_loop.py`.

Targeted CV regression suite (recommended before live sessions):

```bash
python -m pytest tests/test_log_parser.py tests/test_state_tracker_log.py \
  tests/test_model_alignment.py -q
```

---

## Documentation index

| Doc | Contents |
|-----|----------|
| [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md) | Status, runbook, known gaps for the next agent |
| [docs/architecture_map.md](docs/architecture_map.md) | Module → pipeline map (incl. CV bridge) |
| [docs/action_output_space.md](docs/action_output_space.md) | Doubles combo / per-slot action indices |
| [docs/teampreview.md](docs/teampreview.md) | Bring-4 / preview training notes |
| [docs/mega_evolution.md](docs/mega_evolution.md) | Mega signal in training |
| [setup_showdown.md](setup_showdown.md) | Local Showdown for sim / smoke tests |

---

## Credits & acknowledgements

This project builds on the Pokémon competitive community and open-source tooling:

| Resource | Role |
|----------|------|
| **[Pokémon Showdown](https://github.com/smogon/pokemon-showdown)** ([Smogon](https://www.smogon.com/)) | Battle engine, protocol, simulation server for training and log replay |
| **[poke-env](https://github.com/hsahovic/poke-env)** | Python interface to Showdown; pokedex, moves, battles |
| **[VGCPastes](https://docs.google.com/spreadsheets/d/1axlwmzPA49rYkqXh7zHvAtSP-TKbM0ijGYBPRflLSWw/edit)** | Opponent team pool (Champions Reg M-A replicas) |
| **[Pikalytics](https://pikalytics.com/)** | Meta usage / spreads for Reg M-A imputation |
| **[Bulbagarden Archives](https://archives.bulbagarden.net/)** | Champions menu sprites for species recognition |
| **Stable-Baselines3 / sb3-contrib** | Maskable PPO training |
| **EasyOCR / OpenCV** | Live battle-log and HUD OCR |

Pokémon © Nintendo / Game Freak / The Pokémon Company. This is an independent fan project; not affiliated with or endorsed by those companies. Pokémon Champions is a product of The Pokémon Company.

Battle replay logs used for BC training are parsed from Showdown-compatible protocol text. Team pastes and meta spreads are credited to their original authors via VGCPastes / Smogon threads where applicable.

---

## License

See repository license file if present. Third-party assets (sprites, scraped teams) remain subject to their respective sources' terms; use responsibly and do not redistribute bulk scraped data without attribution.
