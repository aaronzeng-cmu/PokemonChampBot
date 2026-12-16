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
Switch (OBS camera) ──► perception + species CNN ──► SwitchBattleStateMachine ──► md_channel_session ─┴► NativeSlotPolicyV2 top-3 ──► HUD :8788
                                                                   └──► switch_damage_bridge ──► Battle Helper (Node worker) ──────────┘

LDPlayer (Frida, read-only) ──► direct_reader ──► observation_adapter ──► Battle Helper service ──► damage/speed (Node engine worker) ──► PySide6 UI
```

## Shared self-play runtime (`src/doubles/selfplay/`)

| Module | Responsibility |
|---|---|
| `native_slot_policy.py`, `native_slot_policy_v2.py` | `SlotObservation` layout and the `NativeSlotPolicyV2` actor-critic |
| `md_channel_session.py` | Pure-Python Showdown player-channel reader: observation (1,688 columns) and joint mask (2,569 actions), parity-tested against `pikapro` |
| `slot_v2_search.py` | OTS simultaneous Bayesian matrix-game search, stat-point prior, `SearchBridge` to the Node engine |
| `slot_v2_showdown_handler.py` | `pikapro.showdown` handler that plays the policy over a real Showdown server connection (`scripts/play_showdown_v2.py`) |
| `pikapro_env.py` | `FORMAT` and the version-checked `load_pikapro()` |
| `common.py` | `ROOT`, `require`, strict JSON, output/bindings, PPO helpers (GAE, RNG state, parameter hash) |
| `provenance.py`, `replay_html.py`, `validation_sources.py` | Hashing/JSON writing, replay page template, import closure for the cluster bundle |
| `scripts/selfplay_m5_search_bridge.js` (+ `selfplay_reference_env.js`, `selfplay_actions.js`, `selfplay_knowledge.js`) | Node side of `SearchBridge`: hosts battles and actor-visible worlds on the pinned engine |
| `src/doubles/planning/matrix_game.py` | Regret-matching Bayesian matrix-game solver |

## Switch live advisor

[Switch Play](../scripts/run_switch_play.py) starts the advisor and displays the live game, advice and damage panel. At preview [format detection](../src/cv_bridge/switch_format.py) routes Doubles to the v3 path above and Singles to [SwitchSinglesPolicyAdvisor](../src/cv_bridge/switch_singles_advisor.py) and native tranche 4 seed 0. The [cached replay](AGENT_HANDOFF.md#switch-vision-roadmap) exercises a fixed Doubles team. Test auto-detection and cartridge order through the live entry point as well.

| Module | Responsibility |
|---|---|
| `scripts/run_switch_live_advisor.py` | CLI, camera/video sources, promoted `state_machine_v1` loop (`--legacy-tracker` A/B flag, `--no-damage`), `/api/catalog` & `POST /api/override` endpoints, live Battle Helper damage calc wiring, web HUD (`web/switch_advisor/`) |
| `src/cv_bridge/switch_state_machine.py` | Single-owner 4-physical-slot battle state machine (`FrameObservation`, vacancy/Commander/occlusion, party active-card bench reconciliation, auto opponent nickname binding, voluntary vs forced party screen, advice expiry/pending gate, real Champions PP, sticky manual overrides) |
| `src/cv_bridge/switch_damage_bridge.py` | Warm Battle Helper Reg M-D damage & speed bridge (`BattleHelperService` + pinned Showdown Node worker) annotating Top-3 recommendations and feeding outgoing/incoming damage + speed order to the live HUD |
| `src/cv_bridge/switch_live_advisor.py` | Legacy `SwitchBattleMemory` + fixed-slot `SwitchPolicyAdvisor` adapter (`pikapro 0.3.0`, `|-weather|Snowscape`, stat-change/Seed popup/nickname parsing, temporary no-Snow `Aurora Veil` guard, dual hashes) |
| `src/cv_bridge/hud_crop_classifier.py` | Lightweight 3-class Battle-HUD card readability/occupancy CNN (`TinyCropCNN`, temperature scaling) for targeted vision experiments |
| `scripts/evaluate_switch_advisor_replay.py`, `scripts/run_switch_vision_oracle.py`, `scripts/run_switch_crop_experiment.py` | Side-by-side legacy vs state-machine replay scorecard, 3-tier corrected-input vision oracle (`L0 -> L1 -> L2 -> L3`), and session-grouped crop experiment (`docs/evidence/switch-vision-*.json`) |
| `src/cv_bridge/perception.py`, `ocr_utils.py`, `battle_log_parser.py`, `battle_event_pipeline.py` | Screen state, OCR, battle-text parsing |
| `src/cv_bridge/species_classifier/`, `sprite_matcher.py` | 420-class species CNN (`assets/species_cls.pt`) and icon matcher |
| `src/cv_bridge/ui_coordinates.json`, `templates/*_switch.png`, `tools/annotate_regions.py` | Calibrated regions/templates and the region annotator |
| `scripts/train_species_classifier.py` | Synthetic data + YOLOv8-cls retraining |

## Exhibition

`src/doubles/exhibition/service.py` runs rooms on the pinned engine, keeps each side's request on
its own channel, writes terminal results exactly once to SQLite and keys the scoreboard by
regulation/model/sheet mode. `scripts/run_exhibition_server.py` serves the HTTP API and
`web/exhibition/`, whose team picker offers each opponent in `/api/config` `models` (policy only,
policy + OTS search) and sends the choice as `model_version`. `scripts/verify_exhibition_local.py`
is the end-to-end check.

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

The helper's Node engine, dex bundles and reference fixtures all come from the pinned engine above:
`config/showdown.py` resolves it from `config/simulator/pokemon_showdown.json` (`SHOWDOWN_DIR`
overrides it). Data refresh: `scripts/refresh_battle_helper_data.py` (`--dex`, `--reference`,
`--index`), `fetch_pikalytics_meta.py`, `build_dex_cache.py`, `fetch_md_competitive_teams.py`.
The public-team index reads `teams/<reg>_competitive/` (helper manifest marks inferred spreads,
which are dropped) and falls back to the VGCPastes pool in `teams/opponents/`.

## Singles

`src/singles/` (players, preview, masks, RL) plus native Pikapro M-D self-play in `src/singles/selfplay/native_singles_policy.py` (`SinglesSlotObservation`, `NativeSinglesPolicyV1`, semantic action codec), with shared state encoding in `src/core/` and `src/doubles/{data,battle,planning,teams,rl,evaluation}`. Scripts: `fetch_md_singles_teams.py` (3-way train/dev/sealed-final split + legacy exposure audit), `eval_singles_baselines_round_robin.py` (Showdown dev round-robin), `verify_singles_native_parity.py` (Showdown vs `pikapro` parity + unrevealed-set invariance), `selfplay_singles_train.py`, `verify_singles_train_receipt.py`, `verify_singles_baselines.py`, `parse_replays.py`, `train_bc.py`, `train_preview.py`, `train_rl.py`, `evaluate_singles.py`.

## Doubles v3 & pool-wide team discovery scripts

`scripts/build_md_v3_datasets.py` (spread-prioritized `md_train_roster_v3.json` + sealed 100%-published-spread `config/selfplay/md_final_panel_v2.json`), `scripts/selfplay_md_engaging_package_v3.py` (MIT Engaging v3 bundle with pinned historical anchors `w256`/`v1`/`v2`), and `scripts/evaluate_md_team_pool.py` (2-stage mirrored native tournament + Bradley-Terry Elo ranking across the full Reg M-D team pool).

## Config and data

| Path | Responsibility |
|---|---|
| `config/regulation.py` | Single regulation switch; derived format IDs and file names |
| `config/settings.py`, `config/helper_paths.py` | Paths and knobs |
| `config/selfplay/md_final_panel_v{1,2,3}.json`, `md_singles_{dev_pool,final_panel}_v1.json` | Doubles panels v1–v3 have been used. Keep the Singles final sealed. See the [qualification plan](SELFPLAY.md#current-deployment-priority). |
| `data/reg_md/` | Engine manifest, dex export, dev pool, competitive teams, training rosters (`v1`/`v2`/`v3` + Singles split manifest & roster), official allowlists |
| `data/reg_mc/mc_train_roster_921.json` | Historical M-C training roster (release-gate legality set, carryover source) |
| `teams/` | Switch team, Singles teams/opponents, helper public teams (`reg_md_competitive/`, `opponents/`) and meta caches (`meta/pikalytics_reg_md.json`, `meta/dex_reg_md.json`) |
