# Architecture map

This map covers the active Pokémon Champions doubles & companion pipelines (`CURRENT_REGULATION = "MD"` in `config/regulation.py`). For current status, live commands, and safety constraints, start with [AGENT_HANDOFF.md](AGENT_HANDOFF.md), [selfplay/BUILD_PLAN.md](selfplay/BUILD_PLAN.md#current-position), and [DIRECT_READER_HANDOFF.md](DIRECT_READER_HANDOFF.md).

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

The OCR route remains the tap backend. Direct-memory observations drive a
private A.3 clone during `memory-battle` recordings (`a6_canary.jsonl`) and
during no-tap ShadowLoop journal follow/replay (`shadowloop_direct_follow.jsonl`
/ `shadowloop_direct_policy.jsonl`). ShadowLoop never attaches Frida; the
recorder owns the attach. Taps, `command_ready`, and `state_authority` stay false.

### Direct-memory reader

| Module | Responsibility |
|---|---|
| `src/cv_bridge/direct_reader.py` | Attach lifecycle, build/hash validation, bounded journals, screenshots, and failure handling |
| `src/cv_bridge/direct_reader_memory.js` | Passive Frida reads of reviewed UI-owned state |
| `src/cv_bridge/il2cpp_metadata.py` | Installed IL2CPP metadata parsing and type validation |
| `src/cv_bridge/direct_ui_policy.py` | Explicit allowlist for bounded native UI traversal |
| `src/cv_bridge/direct_hud_adapter.py` | Freshness- and integrity-gated HP/Battle Info normalization |
| `src/cv_bridge/direct_observation.py` | Combined typed observation; default battle journals store this instead of raw Frida graphs |
| `src/cv_bridge/direct_field_review.py` | Accumulate-only native weather/terrain/Tailwind/Light Screen joins and unknown-ID inventory |
| `src/cv_bridge/direct_legality.py` | Fail-closed packet-local negative legality sketch (choice-lock, zero-PP, faint, switch-error) |
| `src/battle_archive.py` | Streaming PCB Battle Log 1.0 writer, validator, transcript renderer, and verified gzip finalizer |
| `src/cv_bridge/direct_battle_log.py` | Conservative direct-subtitle adapter for `battle.pcb.jsonl.gz` and `battle.txt` |
| `src/cv_bridge/direct_native_ids.py` | First-seen MdId sidecar plus unnamed-volatile context for later offline joins |
| `src/cv_bridge/direct_live_canary.py` | A.6 logs-only private-clone canary (`a6_canary.jsonl`); cannot tap |
| `src/cv_bridge/direct_policy_source.py` | A.6 Frida journal ingest into the private clone; live vs replay clocks; OCR stays diagnostic; cannot tap |
| `src/battle_helper/direct_ingress.py` | A.6.1 helper journal replay/follow; requires timestamps; never constructs the tap executor |
| `scripts/replay_direct_a6_canary.py` | Offline byte-identical rebuild of `a6_canary.jsonl` from a journal |
| `scripts/replay_direct_shadow_loop.py` | No-tap ShadowLoop replay of a Frida journal (`shadowloop_direct_policy.jsonl`) |
| `src/cv_bridge/direct_backend.py` | `ocr` / `direct-shadow` / `direct-primary-no-input`; journal tail + OCR failover; taps stay OCR-only |
| `src/cv_bridge/direct_text.py` | Direct subtitle/text evidence normalization |
| `scripts/direct_reader_server.py` | Reader process entry point |
| `scripts/capture_direct_text.ps1` | Short bounded capture wrapper |
| `scripts/record_direct_battle.ps1` | Combined bounded battle recorder |
| `scripts/replay_direct_observations.py` | Streaming replay into guarded observations |
| `scripts/analyze_direct_native_ids.py` | Offline first-seen MdId sidecar from a session journal |
| `scripts/index_direct_battle.py` | Screenshot/evidence indexing |
| `scripts/compare_direct_shadow.py` | Reviewed direct-versus-OCR shadow report |

Direct history and popup data are evidence, not authoritative tracker mutations.
Direct observations currently expose `state_authority=false` and
`command_ready=false`.

### OCR and control bridge

| Module | Responsibility |
|---|---|
| `src/cv_bridge/switch_live_advisor.py` | Read-only Switch 1.3.0 live shadow advisor: OBS/UVC capture, Team Preview `1..4` ribbons, bring-4/faint/boost/field/Choice tracking, and `NativeSlotPolicyV2` Top-3 recommendations |
| `src/cv_bridge/species_classifier/` | 420-class Reg M-D YOLOv8-cls species CNN (`assets/species_cls.pt`) + synthetic generator + pHash fallback recognizer |
| `scripts/run_switch_live_advisor.py` | Switch 1.3.0 live & offline `.mkv` advisor CLI + dark-mode web HUD (`web/switch_advisor/`) |
| `src/cv_bridge/emulator_bridge.py` | ADB screenshots and taps (legacy Android/emulator path) |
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

## Policy, self-play, search, and exhibition

The active VGC doubles policy is **`NativeSlotPolicyV2`** under `src/doubles/selfplay/` (promoted default: `cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt`, `20.97M` cumulative games), backed by `pikapro==0.3.0` (`1,688` observation columns, `2,569` joint actions) and pinned Showdown `fa76963`. Legacy replay-BC/PPO paths below use a separate `(39, 25)` checkpoint and action contract. See [selfplay/BUILD_PLAN.md](selfplay/BUILD_PLAN.md#current-position).

| Path | Responsibility |
|---|---|
| `src/doubles/selfplay/native_slot_policy_v2.py` | Active `NativeSlotPolicyV2` architecture (`width=256`, slot-conditioned joint actor + value critic) |
| `src/doubles/selfplay/md_channel_session.py` | Pure-Python Showdown player-channel reader + native `pikapro` parity (`open_channel_session`) |
| `src/doubles/selfplay/slot_v2_search.py` | Qualified OTS simultaneous Bayesian matrix-game search (`SlotV2MatrixSearcher`, leak-free `default_training_point_prior`, `SearchBridge`) |
| `src/doubles/exhibition/service.py` | Thread-safe Showdown-backed exhibition service + SQLite scoreboard (`md_tranche_v2_5m_85md_seed0_policy` & `*_search`), served by `scripts/run_exhibition_server.py` + `web/exhibition/` |
| `scripts/selfplay_slot_v2_train.py` | Resumable/transferable PPO self-play trainer (`pikapro` `VecEnv`, cluster-ready) |
| `src/core/data/` | Shared battle state, perspectives, roster and token encoding (legacy BC/PPO) |
| `src/core/model/` | Transformer and preview models plus checkpoint contracts (legacy BC/PPO) |
| `src/core/training/` | Dataset, split, objective, and supervision contracts (legacy BC/PPO) |
| `src/doubles/data/` | Doubles replay parsing, action codecs, masks, and semantic actions |
| `src/doubles/battle/` | Canonical inference, joint scoring, move order, and action utilities |
| `src/doubles/players/` | poke-env BC and baseline players |
| `src/doubles/rl/` | Doubles Maskable PPO environment and evaluation support |
| `src/doubles/planning/` | Team preview, belief state, Bayesian matrix-game solver (`matrix_game.py`), and bounded lookahead |
| `data/reg_md/` | Active M-D pinned Showdown manifest/dex (`fa76963`), competitive teams, `md_dev_pool_v1.json`, and `md_train_roster_v2.json` (`1,414` teams) |
| `teams/` | Switch Ranked team (`teams/reg_md_team.txt`), live manifests, Showdown teams, and opponent pools |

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

The standard and lean companion launchers delegate to the same
`src/battle_helper/cli.py`. `runtime.py` selects recording diagnostics and the UI
settings namespace; calculators, data, observations, and widgets remain shared.
Use `scripts/start_battle_helper_lean.cmd` for the lean profile and
`scripts/start_battle_helper.cmd` for the standard profile. See
[runtime separation and browser feasibility](battle_helper_performance.md).

```text
snapshot source                      analysis
  observation_adapter.py  ->  service.py  ->  render.py / ui/ (PySide6 companion)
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
| `src/battle_helper/team_index.py`, `providers/` | Offline public-team matching, in-game spreads, Mega stones ≥ 10% |
| `src/battle_helper/upstream_data.py`, `meta_cache.py`, `meta_refresh.py` | Validated direct Singles/Doubles API reads, bounded per-user cache, live background refresh |
| `src/battle_helper/observation_adapter.py` | Read-only tracker and direct-stream snapshot adapters; fail closed on missing timestamps |
| `src/battle_helper/service.py`, `render.py` | Orchestration and the text view |
| `src/battle_helper/ui/` | Offline PySide6 companion, compact overlay, Qt-free `HelperPresentation`, numeric speed line, Pokémon reference cards |
| `src/battle_helper/localization.py`, `ui/localization.py` | One preference for all ten Champions languages, offline names and display-only Qt translations |
| `src/cv_bridge/game_language.py`, `japanese_game_language.py`, `international_game_language.py` | Conservative localized visible-text normalization before existing observation/event parsing; authored European/Korean grammar JSON under helper resources |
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
