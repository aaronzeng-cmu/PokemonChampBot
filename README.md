# PokemonChampBot

VGC Doubles and Singles AI and live companion tools for Pokémon Champions, on **Regulation M-D**
(`CURRENT_REGULATION = "MD"` in [config/regulation.py](config/regulation.py); Showdown `fa76963`,
`pikapro==0.3.0`).

[Project roadmap and live validation](docs/AGENT_HANDOFF.md#project-roadmap) · [Model results and next experiments](docs/SELFPLAY.md#current-deployment-priority)

| Pipeline | What it does | Start |
|---|---|---|
| **Switch Play** | Read-only game view, advice and Battle Helper in one window. Detects Singles or Doubles at team preview. | `scripts\start_switch_play.bat` |
| **Standalone Switch advisor** | Reads OBS Virtual Camera and shows ranked plays on a web HUD. | `scripts\start_switch_advisor.bat` |
| **Web exhibition** | Showdown-backed battle site where people play the bot; SQLite scoreboard; optional OTS search. | `scripts\start_exhibition.bat` |
| **Self-play training** | PPO self-play on `pikapro`, cluster bundle, Showdown qualification and search gates. | [docs/SELFPLAY.md](docs/SELFPLAY.md) |
| **Battle Helper** | Desktop damage/speed companion fed by a passive emulator memory reader; portable Windows build. | `scripts\start_battle_helper_lean.cmd` |
| **Singles** | Native bring-three self-play with a learned lead and reserves. Switch Play uses tranche 4 seed 0. | [Singles results and replay commands](docs/SELFPLAY.md#regulation-m-d-singles-model-roadmap) |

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

- Doubles uses `cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt` (v3).
- Singles uses `build/singles_tranche4_8m_seed0/final.pt`. Keep the seed 1 checkpoint for paired experiments.
- `src/cv_bridge/assets/species_cls.pt`: species CNN for the Switch advisor (`scripts/train_species_classifier.py` rebuilds it).
- `data/exhibition/exhibition.sqlite`: exhibition scoreboard (created on first run).
- `vendor/direct_reader/`: Battle Helper reader tooling (`scripts/setup_direct_reader.ps1`) and device-pulled game metadata.

## Switch live advisor

For the combined view, run `scripts\start_switch_play.bat`. Check the launch configuration with `python scripts/run_switch_play.py --dry-run`. Enable the OBS WebSocket server for automatic per-battle recordings. The default team exports are `teams/reg_md_team.txt` and `teams/reg_md_singles_team.txt`. Confirm the chosen format and team order at preview.

For the standalone HUD at http://127.0.0.1:8788, start **Recording** and **Virtual Camera** in OBS, then run `scripts\start_switch_advisor.bat`.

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

Serves http://127.0.0.1:8787 and the static UI in `web/exhibition/`. Players pick "Policy only" or
"Policy + search" on the team picker; `--search` only changes which one is preselected.

## Showdown server play

```powershell
python scripts/play_showdown_v2.py --games 4                                    # local pinned server, promoted policy vs pikapro simple_heuristics
python scripts/play_showdown_v2.py --server localhost:8000 --accept --games 3   # wait for challenges to "slotv2"
```

Plays the promoted policy (no search) through `SlotV2ShowdownHandler`; reports go to `logs/showdown_v2/`.

## Battle Helper

`scripts\start_battle_helper_lean.cmd` (lean) or `scripts\start_battle_helper.cmd` (diagnostic
profile). It targets `CURRENT_REGULATION` (M-D) on the pinned engine. Its dex bundles are generated,
not tracked: on a fresh checkout run `python scripts/refresh_battle_helper_data.py --dex` and
`... --format singles --dex` once. The live reader attaches to rooted LDPlayer through Frida and only reads memory; run
`scripts\setup_direct_reader.ps1` once. Portable build: [docs/HELPER_BUILD.md](docs/HELPER_BUILD.md).
User setup: [docs/HELPER_CLEAN_PC_SETUP.md](docs/HELPER_CLEAN_PC_SETUP.md). Ten UI languages:
[docs/HELPER_LANGUAGES.md](docs/HELPER_LANGUAGES.md). Reader safety rules and evidence:
[docs/DIRECT_READER_HANDOFF.md](docs/DIRECT_READER_HANDOFF.md).

## Singles

Run `python -m scripts.eval_singles_casebook` to replay eleven decisions on the current policy. See the [Singles roadmap](docs/SELFPLAY.md#regulation-m-d-singles-model-roadmap) for the paired replacement test and training comparisons.

### Legacy imitation and reinforcement learning baselines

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

The legacy teams are in `teams/singles_bss_team.txt` and `teams/singles_opponents/`.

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
