# PokemonChampBot

VGC Doubles and Singles AI and live companion tools for Pokémon Champions, on **Regulation M-D**
(`CURRENT_REGULATION = "MD"` in [config/regulation.py](config/regulation.py); Showdown `fa76963`,
`pikapro==0.3.0`).

| Pipeline | What it does | Start |
|---|---|---|
| **Switch live advisor** | Reads a docked Switch through OBS Virtual Camera, tracks the battle with CV and a 420-class species CNN, and shows top-3 moves from the promoted self-play policy on a web HUD. Read-only, never sends input. | `scripts\start_switch_advisor.bat` |
| **Web exhibition** | Showdown-backed battle site where people play the bot; SQLite scoreboard; optional OTS search. | `scripts\start_exhibition.bat` |
| **Self-play training** | PPO self-play on `pikapro`, cluster bundle, Showdown qualification and search gates. | [docs/SELFPLAY.md](docs/SELFPLAY.md) |
| **Battle Helper** | Desktop damage/speed companion fed by a passive emulator memory reader; portable Windows build. | `scripts\start_battle_helper_lean.cmd` |
| **Singles** | BC transformer and MaskablePPO Singles players on local Showdown. | `scripts/verify_singles_baselines.py` |

## Setup

```powershell
conda env create -f environment.yml
conda activate PokemonChampBot
pip install -r requirements.txt
python scripts/setup_showdown_engine.py
python -m pytest tests -q
```

Node.js ≥ 22.18 is required. `setup_showdown_engine.py` installs the pinned Showdown engine into
`vendor/showdown-engine/` and checks its build hash. Optional CUDA PyTorch: see `requirements-cuda.txt`.

Local files that are not in git and must exist (or be backed up):

- `cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt`: promoted policy (also `md_tranche_5m_seed0`, `w256_10m_seed0`).
- `src/cv_bridge/assets/species_cls.pt`: species CNN for the Switch advisor (`scripts/train_species_classifier.py` rebuilds it).
- `data/exhibition/exhibition.sqlite`: exhibition scoreboard (created on first run).
- `vendor/direct_reader/`: Battle Helper reader tooling (`scripts/setup_direct_reader.ps1`) and device-pulled game metadata.

## Switch live advisor

In OBS, start both **Recording** and **Virtual Camera**, then run `scripts\start_switch_advisor.bat`.
The HUD is at http://127.0.0.1:8788. Your team is read from `teams/reg_md_team.txt`.

```powershell
python scripts/run_switch_live_advisor.py --list-cameras
python scripts/run_switch_live_advisor.py --source obs --team teams/reg_md_team.txt
python scripts/run_switch_live_advisor.py --video "logs/switch_captures/<recording>.mkv" --video-fps 1.0 --no-web
```

Session logs go to `logs/switch_live/<timestamp>/`.

## Web exhibition

```powershell
python scripts/run_exhibition_server.py --open-browser            # policy only (fast)
python scripts/run_exhibition_server.py --search --open-browser   # qualified OTS search by default
python scripts/verify_exhibition_local.py --device cpu            # end-to-end check (3 games, scoreboard)
```

Serves http://127.0.0.1:8787 and the static UI in `web/exhibition/`.

## Battle Helper

`scripts\start_battle_helper_lean.cmd` (lean) or `scripts\start_battle_helper.cmd` (diagnostic
profile). Its dex bundle is per regulation; on M-D run `python scripts/refresh_battle_helper_data.py --dex`
first (see the known gaps in [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md)). The live reader attaches to rooted LDPlayer through Frida and only reads memory; run
`scripts\setup_direct_reader.ps1` once. Portable build: [docs/HELPER_BUILD.md](docs/HELPER_BUILD.md).
User setup: [docs/HELPER_CLEAN_PC_SETUP.md](docs/HELPER_CLEAN_PC_SETUP.md). Ten UI languages:
[docs/HELPER_LANGUAGES.md](docs/HELPER_LANGUAGES.md). Reader safety rules and evidence:
[docs/DIRECT_READER_HANDOFF.md](docs/DIRECT_READER_HANDOFF.md).

## Singles

```powershell
python scripts/verify_singles_baselines.py --out tmp/singles-check   # validate teams + BC/RL/max-damage battles
python scripts/parse_replays.py --format singles
python scripts/train_bc.py --format singles
python scripts/train_rl.py --format singles
python scripts/evaluate_singles.py
```

`verify_singles_baselines.py` starts its own server on the pinned engine. `train_rl.py` and
`evaluate_singles.py` use poke-env's default local server on port 8000; start one first:

```powershell
cd vendor/showdown-engine/node_modules/pokemon-showdown
node pokemon-showdown start --no-security 8000
```

Teams are in `teams/singles_bss_team.txt` and `teams/singles_opponents/`.

## Layout

| Path | Contents |
|---|---|
| `src/doubles/selfplay/` | `NativeSlotPolicyV2`, Showdown channel reader, OTS search, shared helpers |
| `src/doubles/exhibition/` | Exhibition battle service |
| `src/cv_bridge/` | Switch advisor, perception, species CNN, battle-log parser, direct memory reader |
| `src/battle_helper/` | Battle Helper analysis, UI and portable runtime |
| `src/singles/`, `src/core/`, `src/doubles/{data,battle,planning,teams,rl,evaluation}` | Singles players and the shared state encoding they use |
| `scripts/` | Entry points listed above |
| `data/reg_md/` | Pinned engine manifest, dex export, team pools and rosters |
| `config/` | Regulation switch, paths, engine pin, sealed final panel |
| `docs/` | [Architecture map](docs/architecture_map.md), [agent handoff](docs/AGENT_HANDOFF.md), [self-play](docs/SELFPLAY.md), Battle Helper docs |

`tmp/`, `logs/`, `runs/`, `models/` and `build/` hold local, git-ignored outputs. Nothing in the
pipelines reads from `tmp/`.

Pokémon © Nintendo / Game Freak / The Pokémon Company. This is an independent fan project and is
not affiliated with or endorsed by those companies.
