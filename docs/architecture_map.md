# Architecture map

This map covers the supported Regulation M-C doubles pipeline. For current status
and safety constraints, start with [AGENT_HANDOFF.md](AGENT_HANDOFF.md) and
[DIRECT_READER_HANDOFF.md](DIRECT_READER_HANDOFF.md).

## Live runtime

```text
                 +-> OCR / sprite perception --------------------+
Champions / ADB -+                                              |
                 +-> passive direct reader -> guarded adapter ---+-> tracker
                                                                    |
                                      state tensor + legal masks <--+
                                                                    |
                                      BC/PPO canonical decoder <----+
                                                                    |
                                             shadow output or taps <-+
```

The OCR route remains production. Direct-memory observations remain shadow-only
until ownership, freshness, event completeness, legality, and lifecycle gates are
complete.

### Direct-memory reader

| Module | Responsibility |
|---|---|
| `src/cv_bridge/direct_reader.py` | Attach lifecycle, build/hash validation, bounded journals, screenshots, and failure handling |
| `src/cv_bridge/direct_reader_memory.js` | Passive Frida reads of reviewed UI-owned state |
| `src/cv_bridge/il2cpp_metadata.py` | Installed IL2CPP metadata parsing and type validation |
| `src/cv_bridge/direct_ui_policy.py` | Explicit allowlist for bounded native UI traversal |
| `src/cv_bridge/direct_hud_adapter.py` | Freshness- and integrity-gated HP/Battle Info normalization |
| `src/cv_bridge/direct_observation.py` | Combined typed observation, snapshot-local ownership joins, history and popup candidates |
| `src/cv_bridge/direct_text.py` | Direct subtitle/text evidence normalization |
| `scripts/direct_reader_server.py` | Reader process entry point |
| `scripts/capture_direct_text.ps1` | Short bounded capture wrapper |
| `scripts/record_direct_battle.ps1` | Combined bounded battle recorder |
| `scripts/replay_direct_observations.py` | Streaming replay into guarded observations |
| `scripts/index_direct_battle.py` | Screenshot/evidence indexing |
| `scripts/compare_direct_shadow.py` | Reviewed direct-versus-OCR shadow report |

Direct history and popup data are evidence, not authoritative tracker mutations.
Direct observations currently expose `state_authority=false` and
`command_ready=false`.

### OCR and control bridge

| Module | Responsibility |
|---|---|
| `src/cv_bridge/emulator_bridge.py` | ADB screenshots and taps |
| `src/cv_bridge/frame_stream.py` | Single-owner buffered capture and archive timing |
| `src/cv_bridge/perception.py` | UI state, HP/nameplate OCR, sprites, menus, and preview reads |
| `src/cv_bridge/battle_log_parser.py` | Deterministic battle-text parsing |
| `src/cv_bridge/battle_event_pipeline.py` | Evidence validation, semantic identity, and de-duplication |
| `src/cv_bridge/state_tracker.py` | Live battle state, trajectory tensors, and masks |
| `src/cv_bridge/bc_policy.py` | BC/PPO loading and canonical joint decoding |
| `src/cv_bridge/action_executor.py` | Calibrated move, target, switch, and position tap plans |
| `src/cv_bridge/shadow_loop.py` | Main observe/decide/execute loop |
| `src/cv_bridge/deploy_session.py` | Per-session and per-battle audit logs |

`src/cv_bridge/temporal_observation.py`, `board_reconciliation.py`,
`action_acknowledgement.py`, `control_faults.py`, and `frame_replay.py` provide the
fail-closed temporal-control and replay layers around the core loop.

Runtime flow:

```text
frame/evidence -> perception -> event pipeline -> LiveBattleTracker
               -> (39, 25) history + two 107-entry masks
               -> BC/PPO canonical joint action
               -> shadow record or ActionExecutor taps
```

## Policy and training

| Path | Responsibility |
|---|---|
| `src/core/data/` | Shared battle state, perspectives, roster and token encoding |
| `src/core/model/` | Transformer and preview models plus checkpoint contracts |
| `src/core/training/` | Dataset, split, objective, and supervision contracts |
| `src/doubles/data/` | Doubles replay parsing, action codecs, masks, and semantic actions |
| `src/doubles/battle/` | Canonical inference, joint scoring, move order, and action utilities |
| `src/doubles/players/` | poke-env BC and baseline players |
| `src/doubles/rl/` | Doubles Maskable PPO environment and evaluation support |
| `src/doubles/planning/` | Team preview, belief state, and bounded lookahead |
| `teams/` | Live manifests, Showdown teams, opponent pools, and Regulation M-C metadata |

Primary data flow:

```text
scripts/scrape_replays.py
  -> scripts/parse_replays.py
  -> data/processed/bc_dataset.pt
  -> scripts/train_bc.py
  -> models/bc_transformer_latest.pt
  -> scripts/evaluate_model.py / src.cv_bridge.shadow_loop
```

The trained and live paths must share the same tokenizer, feature contract,
legality masks, action indices, and canonical decoder. See
[action_output_space.md](action_output_space.md) and
[pipeline_alignment_audit.md](pipeline_alignment_audit.md).

## Battle helper (passive analysis companion)

A separate, display-only path for manual play. It consumes board snapshots and
produces one `AnalysisSnapshot`; it never sends input and must not construct the
action executor. Status and validation evidence live in
[BATTLE_HELPER_PLAN.md](BATTLE_HELPER_PLAN.md) section 0.

```text
snapshot source                      analysis
  observation_adapter.py  ->  service.py  ->  render.py / future PySide6 panel
    tracker | direct reader        |
    replay | manual spec           +-> speed.py / damage.py -> engine/ -> Node worker
                                   |                            (pinned Champions sim)
                                   +-> team_index.py + providers/ (local caches only)
```

| Path | Responsibility |
|---|---|
| `src/battle_helper/contracts.py` | Provenance-tagged facts, snapshots, candidates, bundles, scenarios |
| `src/battle_helper/results.py` | Roll distributions, KO scope, speed profiles, `AnalysisSnapshot` |
| `src/battle_helper/stats.py` | Champions stat formula, stat-system tagging, displayed-HP inversion |
| `src/battle_helper/dex.py` | Pinned Champions dex bundle access and format legality |
| `src/battle_helper/engine/` | Warm worker client and battle-context construction |
| `src/battle_helper/speed.py` / `damage.py` | Effective Speed and action order; roll ladders and KO scope |
| `src/battle_helper/team_index.py`, `providers/` | Offline public-team matching and metagame fallback |
| `src/battle_helper/service.py`, `render.py` | Orchestration and the text view |
| `tools/champions_engine/` | Node worker, dex dump, and differential reference dump |

The helper owns its own richer representation and does **not** reuse the `(39, 25)`
policy tensor, the 107-entry action masks, or the heuristic
`damage_eval`/`belief_state` estimators.

## Config

| Path | Responsibility |
|---|---|
| `config/regulation.py` | Single `CURRENT_REGULATION` switch; derived Showdown IDs and cache names |
| `config/settings.py` | Paths, training knobs, battle-helper cache/engine settings, and re-exports of the regulation switch |

## Generated local state

`data/`, `models/`, `logs/`, `runs/`, `tmp/`, `.tmp/`, and pytest basetemps are
local artifacts, not source. Preserve reviewed direct-reader recordings under
`logs/direct_reader/` unless a task explicitly targets them.
