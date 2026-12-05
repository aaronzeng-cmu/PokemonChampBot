# PokemonChampBot

PokemonChampBot is a VGC Doubles & Singles AI and live companion for Pokémon Champions (currently active on **Regulation M-D**, `CURRENT_REGULATION = "MD"` in [config/regulation.py](config/regulation.py), pinned to Showdown `fa76963` and PyPI `pikapro==0.3.0`).

Active runtime paths:

- **Switch 1.3.0 live read-only shadow advisor (`scripts/start_switch_advisor.bat`):** Reads docked Nintendo Switch 1080p60 capture (UGREEN 25854 via OBS Virtual Camera) using calibrated Switch CV + a 420-class Reg M-D species CNN (`src/cv_bridge/assets/species_cls.pt`) and emits Top-3 recommendations from the promoted `NativeSlotPolicyV2` (`20.97M`-game M-D self-play policy) on a dark web HUD (`http://127.0.0.1:8788`). Strictly read-only (`no_input_shadow_only`).
- **Personal-site VGC Exhibition (`scripts/run_exhibition_server.py`):** Showdown-like local/deployable web exhibition backed by pinned Showdown and SQLite, supporting both instant policy-only play (`md_tranche_v2_5m_85md_seed0_policy`) and qualified OTS simultaneous Bayesian matrix search (`--search`, `md_tranche_v2_5m_85md_seed0_search`).
- **Legacy Android/emulator OCR bridge & passive direct-memory reader:** Preserved for Battle Helper and emulator replay/shadow workflows.

Read [the agent handoff](docs/AGENT_HANDOFF.md) for current work and
[the architecture map](docs/architecture_map.md) for module ownership.
For the VGC self-play roadmap and milestone evidence, start with
[docs/selfplay/BUILD_PLAN.md](docs/selfplay/BUILD_PLAN.md#current-position).

## Environment

Use Python 3.11 in the `PokemonChampBot` conda environment.

```powershell
conda env create -f environment.yml
conda activate PokemonChampBot
pip install -r requirements.txt
python -m pytest tests -q
```

Optional CUDA packages are listed in `requirements-cuda.txt`.

The lean passive companion has its own launcher, `scripts/start_battle_helper_lean.cmd`;
`scripts/start_battle_helper.cmd` keeps the standard diagnostic profile. Both use
the same helper implementation. See [helper performance notes](docs/battle_helper_performance.md)
for optional data switches, diagnostics, measurements, and a smaller runtime
dependency list in `requirements-helper.txt`.
The shared source helper supports all ten Champions languages: English,
Simplified and Traditional Chinese, Japanese, French, German, Italian,
European Spanish, Korean, and Latin American Spanish. One switch changes its UI and game-text detection;
see [helper languages](docs/HELPER_LANGUAGES.md).
The [standalone release plan](docs/BATTLE_HELPER_RELEASE_PLAN.md) audits the latest
lean recording and describes packaging both profiles from one shared codebase.
The lean Windows private-alpha build is implemented; see
[clean-PC setup and validation](docs/HELPER_CLEAN_PC_SETUP.md),
[portable usage](docs/HELPER_PORTABLE.md), and the
[direct metadata / optional log-sharing contract](docs/HELPER_HOSTED_API.md).

## Active pipeline

```text
Showdown logs/simulation -> state encoder + legality masks -> BC/PPO policy
                                                              |
Champions -> OCR/sprites -> LiveBattleTracker -----------------+-> shadow/taps
          -> direct reader -> guarded observations ------------+-> shadow only
```

The shared policy input is a `(39, 25)` trajectory tensor with two 107-entry
doubles masks. Canonical inference is implemented in
`src/doubles/battle/canonical_inference.py`; the live adapter is
`src/cv_bridge/bc_policy.py`.

Important paths:

- `src/core/`: shared state encoding, models, training contracts, and team helpers.
- `src/doubles/`: doubles action space, replay parsing, legality, simulation, and RL.
- `src/cv_bridge/`: Champions perception, tracking, policy integration, and taps.
- `scripts/`: supported capture, replay, training, evaluation, and validation tools.
- `teams/`: current team manifests, Showdown teams, opponents, and metadata.
- `tests/fixtures/direct_reader/`: screenshot-reviewed direct-reader evidence.

## Passive direct-reader work

The reader performs bounded memory reads through Frida on rooted LDPlayer. It does
not hook game functions, write memory, or send controller input. Current evidence
and exact safety rules are in
[docs/DIRECT_READER_HANDOFF.md](docs/DIRECT_READER_HANDOFF.md).

Run a bounded passive capture from the repository root:

```powershell
& 'C:/LDPlayer/LDPlayer14/adb.exe' devices -l
& ./scripts/capture_direct_text.ps1 -Mode memory-battle -Seconds 240 -RecordScreens
```

Replay a saved session without loading a large journal into memory:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' `
  -m scripts.replay_direct_observations logs/direct_reader/SESSION `
  --output logs/direct_reader/SESSION/observations_new.jsonl
```

Focused verification:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest `
  tests/test_direct_reader.py `
  tests/test_direct_hud_adapter.py `
  tests/test_direct_battle_recorder.py `
  tests/test_direct_ui_graph.py `
  tests/test_direct_observation.py `
  tests/test_direct_shadow_review.py `
  -q -p no:cacheprovider --basetemp tmp/direct_reader/pytest
node --check src/cv_bridge/direct_reader_memory.js
```

## OCR live bridge

Shadow mode observes without taps:

```powershell
python -m src.cv_bridge.shadow_loop --format doubles `
  --team-manifest teams/live_team_manifest.json --team-id <current_team_id>
```

Live execution is intentionally explicit:

```powershell
python -m src.cv_bridge.shadow_loop --format doubles --live --deploy `
  --team-manifest teams/live_team_manifest.json `
  --team-id champions_live_clams `
  --model-path models/bc_transformer_latest.pt `
  --max-battles 5 --poll 0.15
```

The dated `champions_live_clams` profile is an execution-regression fixture, not
an automatically current in-game team. Register and validate a new team before
using a different roster. Deploy sessions are written under `logs/deploy/`.

## Live Switch advisor & web exhibition

Launch the read-only Switch 1.3.0 Ranked shadow advisor (OBS Virtual Camera from UGREEN 25854 + web HUD at `http://127.0.0.1:8788`):

```powershell
scripts\start_switch_advisor.bat
# or replay a recorded OBS capture offline:
python scripts/run_switch_live_advisor.py --video "logs/switch_captures/<recording>.mkv" --video-fps 1.0 --no-web
```

Launch the local VGC Exhibition web server (add `--search` to enable qualified OTS simultaneous Bayesian matrix search by default):

```powershell
python scripts/run_exhibition_server.py --open-browser
python scripts/run_exhibition_server.py --search --open-browser
```

## Training and simulation

The active VGC self-play policy is `NativeSlotPolicyV2` (`width=256`, `cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt`, **20.97M** cumulative games), trained via `scripts/selfplay_slot_v2_train.py` on PyPI `pikapro==0.3.0` (`1,688` observation columns, `2,569` joint action space) and qualified on pinned Showdown `fa76963`. Optional OTS test-time search is implemented in `src/doubles/selfplay/slot_v2_search.py` using leak-free stat-point priors from `data/reg_md/md_train_roster_v2.json`. See the [current build plan](docs/selfplay/BUILD_PLAN.md) and the [October forum research](docs/SELF_PLAY_REPLICATION.md).

To train the legacy replay-based BC policy used by the emulator bridge, start a local
Showdown server using [the setup guide](setup_showdown.md), then run:

```powershell
python scripts/scrape_replays.py
python scripts/parse_replays.py
python scripts/train_bc.py
python scripts/evaluate_model.py
```

Maskable PPO fine-tuning uses `scripts/train_rl.py`. Model promotion must preserve
the same feature, mask, and canonical-decoder contracts used by live inference.

## Documentation

- [Agent handoff](docs/AGENT_HANDOFF.md): concise current status and next work.
- [Direct-reader handoff](docs/DIRECT_READER_HANDOFF.md): evidence and runbook.
- [Architecture map](docs/architecture_map.md): active module-to-pipeline map.
- [Battle archive format](docs/battle_log_format.md): compact, versioned battle
  archives with Showdown events, metadata, uncertainty, and extension rules.
- [Action output space](docs/action_output_space.md): doubles action indices.
- [Pipeline alignment](docs/pipeline_alignment_audit.md): inference parity contract.
- [Raw-frame replay](docs/raw_frame_replay.md): OCR recording/replay contract.
- [Team preview](docs/teampreview.md) and
  [Mega evolution](docs/mega_evolution.md): policy input semantics.

## Secrets and generated artifacts

Copy `.env.example` to `.env` only when optional API-backed tools are needed.
Never commit `.env`. Datasets, checkpoints, captures, training runs, and pytest
basetemps are generated locally and ignored by git.

Pokémon © Nintendo / Game Freak / The Pokémon Company. This is an independent fan
project and is not affiliated with or endorsed by those companies.
