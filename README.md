# PokemonChampBot

PokemonChampBot is a Regulation M-C doubles agent for Pokémon Champions. It uses
a structured battle state and legality masks to run BC or Maskable PPO policies;
it does not feed screenshots directly to the model.

The live pipeline currently has two perception backends:

- The OCR/sprite bridge is the production path and can run shadow or calibrated
  tap execution.
- The passive direct-memory reader is the active development path. It is
  shadow-only, emits explicitly non-authoritative observations, and is being
  validated field by field before it can replace OCR.

Read [the agent handoff](docs/AGENT_HANDOFF.md) for current work and
[the architecture map](docs/architecture_map.md) for module ownership.

## Environment

Use Python 3.11 in the `PokemonChampBot` conda environment.

```powershell
conda env create -f environment.yml
conda activate PokemonChampBot
pip install -r requirements.txt
python -m pytest tests -q
```

Optional CUDA packages are listed in `requirements-cuda.txt`.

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

## Training and simulation

Start a local Showdown server as described in
[setup_showdown.md](setup_showdown.md), then use the Regulation M-C pipeline:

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
