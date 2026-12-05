# Architecture map

Module ownership for the deployed pipelines on Regulation M-D (`CURRENT_REGULATION` in
[config/regulation.py](../config/regulation.py)). Status and next work:
[AGENT_HANDOFF.md](AGENT_HANDOFF.md). Policy details: [SELFPLAY.md](SELFPLAY.md).

```text
                         pikapro (PyPI 0.3.0) VecEnv ──► selfplay_slot_v2_train.py ──► cluster_artifacts/<run>/final.pt
                                                                                                │
pinned Showdown fa76963 (vendor/showdown-engine) ◄── SearchBridge (Node) ◄── slot_v2_search ◄──┤
        ▲                                                                                       │
        └── ExhibitionService (+ SQLite data/exhibition) ◄── web/exhibition ◄── players         │
                                                                                                │
Switch (OBS camera) ──► perception + species CNN ──► SwitchBattleMemory ──► md_channel_session ─┴► NativeSlotPolicyV2 top-3 ──► HUD :8788

LDPlayer (Frida, read-only) ──► direct_reader ──► observation_adapter ──► Battle Helper service ──► damage/speed (Node engine worker) ──► PySide6 UI
```

## Shared self-play runtime (`src/doubles/selfplay/`)

| Module | Responsibility |
|---|---|
| `native_slot_policy.py`, `native_slot_policy_v2.py` | `SlotObservation` layout and the `NativeSlotPolicyV2` actor-critic |
| `md_channel_session.py` | Pure-Python Showdown player-channel reader: observation (1,688 columns) and joint mask (2,569 actions), parity-tested against `pikapro` |
| `slot_v2_search.py` | OTS simultaneous Bayesian matrix-game search, stat-point prior, `SearchBridge` to the Node engine |
| `slot_v2_showdown_handler.py` | `pikapro.showdown` handler that plays the policy over a real Showdown server connection |
| `pikapro_env.py` | `FORMAT` and the version-checked `load_pikapro()` |
| `common.py` | `ROOT`, `require`, strict JSON, output/bindings, PPO helpers (GAE, RNG state, parameter hash) |
| `provenance.py`, `replay_html.py`, `validation_sources.py` | Hashing/JSON writing, replay page template, import closure for the cluster bundle |
| `scripts/selfplay_m5_search_bridge.js` (+ `selfplay_reference_env.js`, `selfplay_actions.js`, `selfplay_knowledge.js`) | Node side of `SearchBridge`: hosts battles and actor-visible worlds on the pinned engine |
| `src/doubles/planning/matrix_game.py` | Regret-matching Bayesian matrix-game solver |

## Switch live advisor

| Module | Responsibility |
|---|---|
| `scripts/run_switch_live_advisor.py` | CLI, camera/video sources, web HUD (`web/switch_advisor/`) |
| `src/cv_bridge/switch_live_advisor.py` | Team Preview and bring-4 tracking, HP/faints, boosts, field, Choice locks, policy recommendations |
| `src/cv_bridge/perception.py`, `ocr_utils.py`, `battle_log_parser.py`, `battle_event_pipeline.py` | Screen state, OCR, battle-text parsing |
| `src/cv_bridge/species_classifier/`, `sprite_matcher.py` | 420-class species CNN (`assets/species_cls.pt`) and icon matcher |
| `src/cv_bridge/ui_coordinates.json`, `templates/*_switch.png`, `tools/annotate_regions.py` | Calibrated regions/templates and the region annotator |
| `scripts/train_species_classifier.py` | Synthetic data + YOLOv8-cls retraining |

## Exhibition

`src/doubles/exhibition/service.py` runs rooms on the pinned engine, keeps each side's request on
its own channel, writes terminal results exactly once to SQLite and keys the scoreboard by
regulation/model/sheet mode. `scripts/run_exhibition_server.py` serves the HTTP API and
`web/exhibition/`. `scripts/verify_exhibition_local.py` is the end-to-end check.

## Pinned engine

`config/simulator/pokemon_showdown.json` and `data/reg_md/showdown_fa76963_manifest.json` name the
engine at `vendor/showdown-engine/node_modules/pokemon-showdown`. `scripts/setup_showdown_engine.py`
installs it from the committed lockfile and verifies `dist/sim/index.js`.
`common.showdown_engine_root()` resolves it for every tool.

## Battle Helper (passive companion)

Display-only: it never sends input and never constructs a tap executor.

| Path | Responsibility |
|---|---|
| `src/battle_helper/cli.py`, `runtime.py`, `portable.py` | Standard/lean/portable entry points and profiles |
| `src/battle_helper/service.py`, `speed.py`, `damage.py`, `engine/` | Analysis orchestration, speed order, damage via the Node worker (`tools/champions_engine/`) |
| `src/battle_helper/observation_adapter.py`, `direct_ingress.py`, `live_session.py` | Snapshot adapters and the live reader session |
| `src/battle_helper/ui/`, `localization.py` | PySide6 companion/overlay and ten UI languages |
| `src/cv_bridge/direct_*.py`, `direct_reader_memory.js`, `il2cpp_metadata.py` | Passive Frida reader, guarded observations, battle-log adapter |
| `config/helper_paths.py` | Source vs portable paths (reader tooling in `vendor/direct_reader/`) |
| `scripts/build_helper_release.py`, `packaging/` | Portable ZIP build (workspace under `build/`) |
| `server/helper-api`, `server/helper-site` | Optional hosted metadata/log-sharing endpoints (Cloudflare) |

In source mode the helper's Node engine uses `SHOWDOWN_DIR` from `config/settings.py`, which
defaults to the sibling checkout `../pokemon-showdown`, not the pinned M-D engine above.

## Singles

`src/singles/` (players, preview, masks, RL), with the shared state encoding in `src/core/` and
`src/doubles/{data,battle,planning,teams,rl,evaluation}`. Scripts: `parse_replays.py`,
`train_bc.py`, `train_preview.py`, `train_rl.py`, `evaluate_singles.py`,
`run_singles_*eval_pipeline.py`, `verify_singles_baselines.py`.

## Config and data

| Path | Responsibility |
|---|---|
| `config/regulation.py` | Single regulation switch; derived format IDs and file names |
| `config/settings.py`, `config/helper_paths.py` | Paths and knobs |
| `config/selfplay/md_final_panel_v1.json` | Sealed (now spent) 60-family M-D final panel |
| `data/reg_md/` | Engine manifest, dex export, dev pool, competitive teams, training rosters, official allowlists |
| `data/reg_mc/mc_train_roster_921.json` | Historical M-C training roster (release-gate legality set, carryover source) |
| `teams/` | Switch team, Singles teams/opponents, helper opponent pools and meta |
