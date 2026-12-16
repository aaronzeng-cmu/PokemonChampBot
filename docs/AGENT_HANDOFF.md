# PokemonChampBot handoff

[Project roadmap](#project-roadmap) · [Switch replay audit](#switch-vision-roadmap) · [Policy experiments](SELFPLAY.md#current-deployment-priority) · [Architecture](architecture_map.md)

## Project roadmap

**December 16, 2026 · Doubles passes Step 5 on untouched footage; Singles needs one fresh session.** Three frozen-reader sessions from December 13–15 (16 battles, 175 decisions labeled blind) got advice before every menu closed, with no wrong-slot, illegal-target, fabricated-pass, stale or cross-battle command. One Singles phantom turn re-issued a move; the fix makes that session development data. Keep play read-only and preserve learned rankings. [Live Step 5](#switch-vision-roadmap)

| Priority | Work | Evidence needed to finish |
|---|---|---|
| **1 · First advice** | Live on untouched footage: 175/175 covered, first advice p95 1.44 s (Singles turns) and 1.69 s (Doubles turns), at least 43 of 45 move seconds left. Previews 16/16, one per battle. The Switch Play window adds at most a 300 ms poll. Development replay unchanged at 70/70. | Measure capture-to-HUD on a screen recording. No format change happened within a session yet. |
| **1 · Model inputs** | Singles retains revealed moves through switches and faints and counts repeated uses by turn. Both December 13 replacements match native observations and legal masks. Both seeds replayed all eleven cases. | Expand the [Singles checks](SELFPLAY.md#regulation-m-d-singles-model-roadmap) to different team families and opponent policies. |
| **2 · Live validation** | Doubles: 65/65 on two acceptance sessions, zero errors, pivots and vacant slots included. Singles: 110/110 and zero content errors, but one duplicate. [Scorer](../scripts/score_switch_live_session.py) and [blind labels](../tests/fixtures/switch_advisor/labeled_live_dec13_15.json). | Score one fresh untouched Singles session. Commander stays unqualified until footage exists. |
| **2 · Playing strength** | The Doubles switch benefit after Fake Out reversed on validation families and against direct attacks. Hold training. Live Doubles went 3–4 (two wins by forfeit) with v3 advising a voluntary switch on 18 of 94 slot-actions, all followed. Singles went 8–1. | Beat the incumbent on independent matchups without losing ordinary games to a new bias. Compare switch-heavy lines offline with [paired controls](SELFPLAY.md#current-deployment-priority) before funding another full run. |
| **3 · Distribution** | Preserve the working models, team exports, fixtures and engine pin in a reproducible checkout. Verify the exhibition bundle and passive Battle Helper independently. | Restore both policies by hash, reproduce both casebooks and pass the local checks below before a release. Hosting and live LDPlayer verification remain separate steps. |

**What changed the priorities.** [Doubles v3](evidence/md-v3-qualification-final60v2.json) scored 56.46% against v2. [V4](evidence/md-v4-qualification-final60v3.json) scored 49.79% against v3, and none of the [status pilots](SELFPLAY.md#doubles-roadmap-for-encore-disable-and-perish-trap) beat v3’s 345/384 development result. Both [Singles seeds](evidence/singles-tranche4-scale-eval-v1.json) beat tranche 2, yet they disagree on the two December 13 replacement cases in the [casebook](../scripts/eval_singles_casebook.py). These comparisons support keeping the current defaults. None estimates a Ranked win rate.

**Local checks on December 13.** With Qt offscreen, `python -m pytest tests -q -rs` passed 2,102 tests and skipped 15 for missing logs or unsuitable fixtures. All 29 exhibition UI tests passed (`node --test "tests/exhibition_ui/*.test.mjs"`). The pinned Showdown engine, local CPU exhibition with resume and scoreboard, [staged helper self-check](HELPER_BUILD.md#verification) and all 12 Switch Play smoke checks passed. The smoke test exercises the server, video, damage panel and shutdown on a Doubles recording. It does not score the advice.

**Release work.** The working tree has [late-reply protection](../tests/selfplay/test_slot_v2_search.py) absent from the separate `exhibition-redesign` branch at `b4fd3a7`. Keep the Python and Node changes together when integrating. Verify Standard and Expert from the [staged bundle](../deploy/exhibition/stage.py), then test queueing, memory limits and a scoreboard restore before public hosting. Confirm passive attach, reconnect and a battle reset on LDPlayer. The Switch damage panel works independently of that device check.

## Environment

- Conda env `PokemonChampBot` (Python 3.11): `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe`.
  Run scripts and pytest from the repository root.
- Node.js ≥ 22.18. Pinned Showdown engine: `python scripts/setup_showdown_engine.py` →
  `vendor/showdown-engine/node_modules/pokemon-showdown` (`fa76963`, Regulation M-D).
- `CURRENT_REGULATION = "MD"` in `config/regulation.py` is the only regulation switch. Do not hardcode
  format IDs or `reg_md` paths in new code.
- Back up the local Doubles checkpoint under `cluster_artifacts/`, both Singles checkpoints under
  `build/singles_tranche4_8m_seed{0,1}/`, the species CNN, reader tooling, exhibition database and recordings.
  The pre-cleanup snapshot is `2226ef2`. Agent-only notes live in `.agent-docs/CONTEXT.md`.

## Deployed pipelines

| Pipeline | Entry point | Verify |
|---|---|---|
| Switch Play (read-only) | `scripts\start_switch_play.bat` runs OBS, advisor and helper together. Default format is auto. | `python scripts/run_switch_play.py --dry-run`, `python scripts/smoke_switch_play.py` and the [replay checks](#switch-vision-roadmap) |
| Standalone Switch advisor | `scripts\start_switch_advisor.bat` (HUD on port 8788). Use `--format doubles --legacy-tracker` for historical comparisons. | `python scripts/run_switch_live_advisor.py --video "logs/switch_captures/<rec>.mkv" --video-fps 1.0 --no-web` |
| Web exhibition | `scripts\start_exhibition.bat` (players choose policy or policy + OTS search; `--search` sets the default) | `python scripts/verify_exhibition_local.py --device cpu` |
| Showdown server play | `scripts/play_showdown_v2.py` (local pinned server by default; `--accept`, `--challenge`, `--server`) | `python scripts/play_showdown_v2.py --games 4` |
| v3 self-play training / qualification | `scripts/selfplay_slot_v2_train.py`, `qualify_md_checkpoint.py`, `qualify_md_search.py` | [SELFPLAY.md](SELFPLAY.md) |
| Battle Helper (M-D) | `scripts\start_battle_helper_lean.cmd`; portable build per [HELPER_BUILD.md](HELPER_BUILD.md) | `python -m pytest tests -q -k "battle_helper or direct"`; staged `--self-check` ([HELPER_BUILD.md](HELPER_BUILD.md#verification)) |
| Native Singles | `scripts/selfplay_singles_train.py` and `scripts/eval_singles_native_pilot.py` | `python -m scripts.eval_singles_casebook` and `python -m pytest tests -q -k singles` |

Promoted policy (Dec 8): `cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt` (`NativeSlotPolicyV2`, width
256, file `8461fdac…`, model `7eb69c3dde97…`, 26.21M games); previous default v2 (`dca7f21449dc…`) stays for A/B.
Deployment checks: [md-v3-deployment-check.json](evidence/md-v3-deployment-check.json). Species CNN: 420-class `species_cls.pt` (98.17% val top-1).

## Cleanup decisions (Dec 5, 2026)

- Kept: Switch advisor, exhibition, v3 training and M-D eval tools, Battle Helper (with the passive
  direct reader it needs), Singles. Removed: emulator OCR tap bridge (`shadow_loop`, `emulator_bridge`,
  `deploy_session`, frame replay), doubles replay-BC/PPO experiments, all self-play research
  milestones (P0–P3CD, M2–M8 studies), their configs, tests and docs.
- Deployed self-play code imports only `src/doubles/selfplay/{common,provenance,native_slot_policy*,
  md_channel_session,slot_v2_search,pikapro_env,replay_html,slot_v2_showdown_handler,validation_sources}`.
- The two current M-D eval runners moved from `tmp/` into `scripts/qualify_md_checkpoint.py` and
  `scripts/qualify_md_search.py`. The optional M-C control replay (`--mc-control-manifest`,
  `--mc-engine`) needs a frozen `aa6d5f0` engine that is no longer kept locally.
- Vendored inputs: `data/reg_mc/mc_train_roster_921.json` (M-C roster), `data/reg_md/official/*.html`
  (Nintendo allowlists), `docs/evidence/*.json` (reports behind the current model and search).

## Battle Helper on M-D (Dec 5, 2026)

- Engine, dex and fixtures come from the pinned `fa76963` engine: `config/showdown.py` resolves
  `SHOWDOWN_DIR` from `config/simulator/pokemon_showdown.json`; the JS tools require `--showdown` and
  `--format` and read the commit from npm's lock. Dex bundles (git-ignored) are rebuilt with
  `python scripts/refresh_battle_helper_data.py --dex` (and `--format singles --dex`). M-D adds 32
  species (Heatran/Latias/Latios and their Megas, the Regis, Tatsugiri forms…), 12 items and Aura Guard.
- The reference damage fixture regenerated on M-D is identical to M-C except provenance.
- Inputs: `teams/meta/pikalytics_reg_md.json` (59 species, `fetch_pikalytics_meta.py --top 50`),
  `teams/meta/dex_reg_md.json` (`build_dex_cache.py`; both scripts restored after the cleanup), public
  teams from `teams/reg_md_competitive/` (528 teams; 516 Limitless OTS sets have heuristic stat points,
  which the helper drops). Index: 615 teams, 474 rosters, 158 species.
- championsbattledata.com's index grew to 22 MB in season M9; `validate_index` now compacts it to
  ~130 KB (non-daily sources and displayed stats). Live refresh of M-D species verified.
- The December 8 [corpus refresh](../scripts/fetch_md_competitive_teams.py) supersedes the December 5 counts. It includes the new VGCPastes tab and brings the competitive pool to 2,050 teams. The helper still drops inferred and partial spreads.
- Staged portable bundle `--self-check` passes; helper+direct suite runs in one process (1,339 passed).
- Auto-connect without `adb.exe` now waits with a status message instead of a modal dialog (the
  dialog was what hung test runs).

## Known gaps

1. LDPlayer is not installed on this machine, so the helper's live mode is untested here on M-D.
   The direct reader identifies Pokémon by in-game name, so new M-D species need no reader tables.
2. In-game usage season → regulation mapping for M-D is unconfirmed (cache marks it `unknown`).
3. `state_machine_v1` is in use. Doubles passed operational acceptance on the December 14–15 sessions, except Commander. Singles acceptance needs one fresh session after the December 16 turn-evidence fix. See the [Switch vision roadmap](#switch-vision-roadmap).

## Dec 5 Switch session audit (`logs/switch_live/20261205_104134`)

Two ranked battles with v2: battle 1 lost (70 VP; value 59% → 1%), battle 2 won (300 VP with
performance bonus; value 71% → 99.8%). The log contains 24 successful recommendation events and 294 state changes, including 185 transitions between ANIMATION and UNKNOWN. Processing time on state-change frames had a median of 389 ms and maximum of 753 ms. Recommendation correctness and missed opportunities require video labels.

## v2 on the Switch team

`qualify_md_checkpoint.py --switch-team-only`: v2 vs v1 with `teams/reg_md_team.txt` against all
60 held-out panel teams, 960 games: **52.9%** (95% CI 49.3–56.6%, +20 Elo)
([md-v2-switch-team-h2h.json](evidence/md-v2-switch-team-h2h.json)). The policies alternate between the fixed team and each opponent roster. This interval includes 50%. Report a separate fixed-team-as-pilot arm for a deployment-specific strength claim.

## Switch vision roadmap

**December 16 · Step 5 on untouched live sessions: Doubles passes, Singles needs one more session.** The December 13 22:38 (Singles), December 14 21:50 and December 15 20:01 (Doubles) sessions ran on the reader and checkpoints frozen since December 13 02:00. Decision windows were [labeled blind](../tests/fixtures/switch_advisor/labeled_live_dec13_15.json) from the OBS recordings before the journals were opened, then [scored against the live publications](evidence/switch-live-step5-dec13-15.json). [Review](../.agent-docs/audit-20261216.md)

| Format | Battles | Covered | First advice p95, turns / replacements | Duplicates | Wrong slot, illegal target or switch, fabricated pass, stale, cross-battle |
|---|---:|---:|---|---:|---:|
| Singles | 9 | 110/110 | 1.44 / 1.46 s | 1 | 0 |
| Doubles | 7 | 65/65 | 1.69 / 1.35 s | 0 | 0 |

Latencies run from the first labeled menu frame to publication and are upper bounds. Recording names carry whole seconds, and the Switch Play window adds at most one 300 ms poll. The duplicate was a phantom turn: Move Info's footer "Terminology  B Close" counted as a battle-log line because "close" is in Close Combat. `_is_turn_evidence_log` now rejects menu-panel words, so the Singles session becomes development data. Journals now record every `advice_status` change. The older journals logged status only on screen changes and flagged seven post-replacement turns as stale. Segment replays (`--video-start/--video-end`) showed the replacement advice expiring 0.7 s after the party screen closed. The footage now covers Flip Turn, U-turn and Parting Shot replacements, ally A vacant with B alive, ally B vacant and a double replacement. Commander remains unqualified.

```powershell
python scripts/score_switch_live_session.py --labels tests/fixtures/switch_advisor/labeled_live_dec13_15.json --out docs/evidence/switch-live-step5-dec13-15.json
```

**December 13 review · Steps 1–3 are in use.** We replayed v3 on 4,169 cached frames from four sessions, six battles and 70 labeled Doubles decisions. All 6 previews, 57 turns and 7 replacements received advice. The scorer flagged zero wrong slots, fabricated passes, illegal opponent targets or cross-battle carryovers. It checks the phase and labeled slots and targets. It cannot establish full move legality or whether the play was good.

| Development labels | Covered | Repeated commands | HUD frames flagged | Exact ally HP at first advice | Exact ally HP at last advice |
|---|---:|---:|---:|---:|---:|
| [December 5](../tests/fixtures/switch_advisor/labeled_decisions_v1.json) | 19/19 | 0 | 0 | 26/26 | 26/26 |
| [December 6, 17:11](../tests/fixtures/switch_advisor/labeled_acceptance_v1.json) | 28/28 | 0 | 1 | 40/40 | 40/40 |
| [December 6, 20:05](../tests/fixtures/switch_advisor/labeled_acceptance_v2.json) | 23/23 | 0 | 2 | 33/33 | 33/33 |
| **Total** | **70/70** | **0** | **3** | **99/99** | **99/99** |

**Development fixes and remaining checks**

1. **First advice.** Five repeated commands across four decisions fell to zero. Identical plays refresh the board and scores without a new announcement. The journal and scorer preserve refreshes separately. Native-scale OCR recovered Incineroar’s 202/202 on all twelve 3 Hz probes at 230–233.7 s. The first command now arrives at 230 s, previously 232 s with 190 HP until 236 s. Both HUDs mark carried HP as unconfirmed.
2. **Confirmation.** The raw counter flags any advice visible during a predicted animation or result. Reading “Communicating…” cleared the command at 1491.5 and 1519 s in the 17:11 video and 841 and 882.5 s in the 20:05 video. The remaining flags at 1489, 879 and 881 s were menu navigation where advice stayed visible as intended. Keep all seven probes.
3. **Live path.** The [offline evaluator](../scripts/evaluate_switch_advisor_replay.py) uses a fixed Doubles team. Separately replaying the first 12 samples at 3 Hz of each December 13 recording through [auto detection and reordering](../scripts/run_switch_live_advisor.py) gave one preview each for Singles, Singles and Doubles. The first recording starts after the initial live detection. Check earlier loading frames, pivots, replacements, party fades, results and the actual format transition in uninterrupted footage. Measure p95/p99 through HUD rendering against the visible timer. Cached CV times omit live capture and rendering.

**Reproduce the development comparison.** Use the project environment with local recordings, the v3 checkpoint and the original observation cache. The [inventory](../tests/fixtures/switch_advisor/session_inventory.json) has 14 development sessions and two Doubles acceptance sessions (December 14 and 15). The scorer records the original and effective splits, observation source, first-advice HP, refreshes and flagged frames. The command below rereads missing HP and confirmation banners from video at the original sample times. Other detectors use cached observations. Omit the cache for an end-to-end perception run. Use a fresh output directory to retain earlier results.

```powershell
foreach ($name in 'decisions_v1', 'acceptance_v1', 'acceptance_v2') {
    python scripts/evaluate_switch_advisor_replay.py --benchmark "tests/fixtures/switch_advisor/labeled_$name.json" --obs-cache-dir build/switch_obs_cache --refresh-evidence --cpu-ocr --out "build/switch_review/$name.json"
}
```

**Step 5 · Operational acceptance.** Freeze the reader and checkpoints, register the fresh whole session and label video before seeing advisor output. Use raw footage and compare with live publications. Require at least 95% of labeled decision opportunities covered in each evaluated format and zero observed wrong-slot, illegal-target, fabricated-pass, stale, duplicate or cross-battle commands. Record abstentions, corrections, unscorable fields and results per phase and session. Leave unseen cases unqualified, currently Commander. A recording used for tuning becomes development data.

<details>
<summary>Original five-step plan and December 5–7 implementation history</summary>

1. **Measure what the player could act on.** Inventory the seven recordings and five live logs present on Dec 5. Group by source session, battle and team. Select development recordings and freeze untouched whole sessions for acceptance, including a different own team. Previously inspected clips and their near-duplicates belong in development. Exclude acceptance footage from classifier backgrounds and threshold tuning. Label decision intervals from video before examining the reader output. Record both physical slots, phase, visible HP, actual selectable move/target or replacement rows, player navigation, confirmation and result. Mark fields that video never reveals as unscorable. Record repeated frames, missed opportunities, revisions, abstentions and reasons. Review disputed labels against neighboring frames. For replay record source timestamps, sampling cadence, capture profile, reader/model hashes and latency. Compare legacy and candidate on identical samples, including dropped frames, transient occlusion and menu backtracking.
2. **Give battle state one owner.** Have the existing detectors emit timestamped observations with slot, crop, confidence and provenance. Reconcile them in a deterministic state machine before constructing the policy request. Keep ally A, ally B, foe A and foe B at fixed indices. Distinguish an unreadable card, a confirmed vacancy, and an occupied but temporarily hidden slot (including Commander). Require positive evidence for a switch, faint, replacement or new battle. Preserve HP, item locks and boosts under a missed read. Track physical screen separately from the reason for a choice: the party screen can mean voluntary switch, forced replacement or cancel. Advance the turn and active decision only on corroborated transitions. Start by wrapping the current memory in replay and running the new tracker in shadow, logging the first decision where outputs diverge.
3. **Make advice expire.** Bind a recommendation to battle, turn, acting slot and decision revision. Validate PP, disabled options, brought bench and target availability against the visible menus as they appear. Carry forward only evidence valid for that occupant and turn. When missing evidence could change the legal command, show a pending state, indicate which menu will resolve it and clear obsolete advice in both the API and HUD. Emit one actionable recommendation per decision, or an explicitly recorded correction. Score a policy recommendation against the set of legal actions at the labeled decision; deterministic policy agreement can additionally be checked with the same weights and sampling mode. Distinguish operator choice from observation error.
4. **Improve recognition from measured error.** Report a confusion matrix for phase, slot assignment, identity, visible HP, menu/target and stale advice, broken out by layout, team, session and phase. Treat the species CNN’s reported 98.17% validation score as synthetic-crop performance. Reuse it and the current anchors. First try the temporal tracker with the *same* detectors. If a material error class remains, label representative real crops or short transitions and train a small phase/card-visibility or icon recognizer for that class. Compare against the rule-based reader on identical held-out footage. Route uncertain/disagreeing examples from new development sessions into the next labeling batch. Choose the next patch by its reduction in wrong decisions per battle.
5. **Promote on held-out decisions.** Proposed first operational gate for read-only advice: cover at least 95% of labeled decision opportunities, with zero observed wrong-slot, illegal-target, stale or duplicate newly issued commands and no cross-battle carryover. Report numerator, denominator, unscorable fields, per-phase coverage, session-clustered uncertainty and remaining timer at capture-to-HUD p95/p99. Include both a true vacancy and a partial read, voluntary and forced switching, preview, result/reset and rare mechanisms in the release scope. If a category lacks examples, list it as unqualified. Reserve additional untouched sessions after using a failed holdout to tune. Keep the legacy reader available for replay comparison. No hardware input or new cluster training is needed for these steps.

**Dec 5–6 promoted implementation, battle audit fixes, Manual Override HUD & Battle Helper Damage Calc.** Steps 1–3 are promoted as default (`state_machine_v1`; `--legacy-tracker` retained for A/B replay; `--no-damage` disables damage calc), with formal Step 5 untouched acceptance checks explicitly deferred for future capture:
- **Inventory & video-verified benchmarks:** `tests/fixtures/switch_advisor/session_inventory.json` (12 OBS recordings / 10 live logs, `12 dev / 0 acceptance`, explicit acceptance gaps), `tests/fixtures/switch_advisor/labeled_decisions_v1.json` (19 labeled decisions across 3 battles + dense 2–4 Hz dropout probes), and `tests/fixtures/switch_advisor/labeled_acceptance_v1.json` (28 labeled decisions across 2 consecutive alternate-team Ranked battles from `20261206_171140`).
- **Single-owner 4-slot state machine & Dec 6 battle fixes (`20261206_010347`, `20261206_033713`, `20261206_102458`, `20261206_171140`, `20261206_182713`):** `src/cv_bridge/switch_state_machine.py`, `src/cv_bridge/switch_live_advisor.py`, `src/cv_bridge/switch_damage_bridge.py`, `scripts/run_switch_live_advisor.py`, and `web/switch_advisor/index.html` preserve fixed `[ally_a, ally_b, opp_a, opp_b]` slots, reconcile active vs. bench cards on `PARTY_SCREEN` via sprite-free left diagonal white-ribbon detection (`x=62..110`, `left_white >= 0.22`) plus right backdrop (`>= 0.28`), an all-`False` eviction guard preserving live active boosts, AND pivot-slot anchoring (`_pending_pivot_species` + `"went back to"` fallback, fixing `20261206_182713` Game 2 T2 `Parting Shot` `FORCE_SWITCH` where purple-bench Incineroar was evicted and downgraded `FORCE_SWITCH` into bogus `TURN_DECISION: move 2 -2, pass`), track partial & full trapping (`Whirlpool`, `Fire Spin`, `Magma Storm`, `Sand Tomb`, `Infestation`, `Wrap`, `Bind`, `Clamp`, `Snap Trap`, `Thunder Cage`, `Mean Look`/`Block`/etc. with Ghost-type immunity, `"was freed from"` clear, trapper-faint/switch-out release, and 5-turn expiry) feeding exact `"trapped": true` into `pikapro` `|request|` so illegal switches are masked natively (plus `TRAPPED` HUD pill), harden `detect_party_opp_fainted_indices()` to aligned `card_ys` (`pink < 0.14`, `dark >= 0.55`, mutually exclusive with live HP bars in `detect_party_opp_hp_percents()`, fixing `20261206_182713` Game 2 T3 `"The Pokémon can't be switched out!"` banner darkening Row 6 into a false Opp Rillaboom faint), add strong-HUD un-faint self-healing + VGC Species-Clause opponent slot deduplication (preventing `[OCCUPIED incineroar, OCCLUDED incineroar]` duplicates) + EasyOCR `"tainted"` faint matching, keep `CONFIRMED_VACANT` sticky when `alive_brought <= 1` (eliminating `17:11` B2 T9–T14 solo-Registeel pending flickers), track consecutive `Protect`/stall streaks (`own_protect_streak`) for non-destructive amber `protect_warnings` (~33% / ~11% odds) + `non_protect_alternative` with damage calc notes without hard-masking legal Protect, track major status (`slp`/`frz`/`brn`/`par`/`psn`/`tox` + cures) and opponent side conditions (`Aurora Veil`/`Reflect`/`Light Screen`/`Tailwind`) into both `pikapro` and `SwitchDamageBridge`, read live opponent HP% bars right off `PARTY_SCREEN` (`detect_party_opp_hp_percents`), emit `|-weather|Snowscape` for `pikapro 0.3.0`, keep `Fake Out` legal via `_own_fresh_entry`, clear lowered stats on White Herb, parse both English stat-stage adverb orders, trigger all 4 Terrain Seeds + `Adrenaline Orb` from popups, strip Champions rank titles & auto-learn `opp_nickname_map`, ignore sub-0.85s menu-fade `ANIMATION` frames, suppress opp HP jitter/spikes/dips, track real Champions 1.3.0 PP (incl. `Protect` `8/8`), and persist both `checkpoint_file_sha256` (`40a0a7d39d5d`) and `model_param_sha256` (`dca7f21449dc`).
- **Temporary heuristic action guards — end goal is removal:** Hand-coded move guards such as the no-Snow `Aurora Veil` mask in `SwitchPolicyAdvisor` are strictly temporary mitigations while CV weather/field tracking matures. **The end goal is to drop heuristic move guards once vision accuracy is high enough**, because manual guards are cumbersome to maintain and can block creative/strong plays from the policy (such as conditional plays around partner weather or niche turns).
- **Live Battle Helper Reg M-D Damage Calculator (`src/cv_bridge/switch_damage_bridge.py`):** Wraps `BattleHelperService` + the pinned Showdown Node worker (`tools/champions_engine/engine_worker.js`) with board-fingerprint caching (`0 ms` on unchanged frames), attaching per-move damage ranges/KO tags (`damage_notes`) directly onto Top-3 recommendations (HUD + console) and rendering a live **Damage Calculator & Speed Order** panel (your outgoing grid, `SEEN`/`META` incoming threats, and Trick-Room-aware speed order) that recalculates immediately on every Manual Override.
- **Sticky Manual Override API, Switch Team Pool & Auto-Detect HUD:** `GET /api/catalog` + `POST /api/override` let operators toggle Weather, Terrain, Trick Room, Side Conditions, Mega Used, Own Slots/Brought/Faint/HP, and fuzzy-search Opponent Slots, Boosts, Items, Abilities, and Enemy Preview Roster with instant recomputation of both policy recommendations and damage estimates; overrides persist across 3 Hz CV polling until cleared or new-battle reset. `load_switch_team_pool()` automatically loads `teams/{REGULATION.team_filename}` plus `teams/{REGULATION.switch_roster_dirname}/*.txt` (currently `teams/reg_md_team.txt` + `teams/reg_md_switch_roster/registeel_raichuy_floette_a1586526.txt` from `pokepast.es/a15865267f5f0a0c`), automatically switches the active team, perception closed-set, state machine, Showdown damage bridge, and HUD catalog from left-column `TEAM_PREVIEW` sprites (fail-closed on ambiguity; supports permuted cartridge row order and double-Mega `Raichu-Mega-Y` / `Floette-Mega` via `changesFrom`), and exposes a 1-click header team dropdown (`select_team` override; `--no-auto-team` disables auto-switching).
- **Verification (Dec 6):** Dev scorecard (`docs/evidence/switch-advisor-replay-scorecard.json`, 1,274 frames across 3 battles): `19/19` coverage, `0` wrong-slot/fabricated-pass/voluntary-party/stale-HUD frames (vs legacy `9` / `3` / `3` / `318`), `64/64` occupancy, `57/57` species, `26/26` ally HP, `28/31` opp HP ±5%, `7/7` boosts, `3.51 ms` policy p95, `5/5` synthetic perturbations. Alternate-team 2-battle Step 5 attempt (`docs/evidence/switch-advisor-acceptance-scorecard-v1.json`, `20261206_171140`, 1,601 frames, 28 decisions across B1 WIN 300 VP + B2 LOSS 132 VP): **`28/28` (100%) coverage**, `92/92` occupancy, `84/84` species, `40/40` ally HP, `44/44` opp HP ±5%, `2/2` preview exact, `23/23` `Floette-Mega`, `14/14` weather/terrain, `0` wrong-slot/fabricated-pass/illegal-target/voluntary-party/cross-battle-carryover (vs legacy `2` wrong-slot, `3` voluntary-party, `602` stale HUD), `3.25 ms` policy p95, `5/5` synthetic perturbations, and post-fix `waiting_for_ally_slot_confirmation` `3 → 0` (replay) / `12 → 0` (live) + `17/17` real `PARTY_SCREEN` keyframes exact (including `b02_t01140s` `v=1135.50s`).
- **Dec 7 Step 5 attempt (`20261206_200558`, NOT promoted):** blind labels [labeled_acceptance_v2.json](../tests/fixtures/switch_advisor/labeled_acceptance_v2.json); deployed-code scorecard [switch-advisor-acceptance-scorecard-v2.json](evidence/switch-advisor-acceptance-scorecard-v2.json): 23/23 coverage, 0 wrong-slot/illegal-target/fabricated-pass, 65/65 species, 33/33 ally HP, 40/40 field, but 2 same-command re-issues in replay and 7 live (opp HP 91↔100 flips, a phantom turn from menu frames read as ANIMATION, a partial party read). Fixed in `switch_state_machine.py` (3-frame opp HP confirmation, log-evidenced turn advance, forced-switch party-row wait); before/after in [switch-advisor-dec7-fix-regression.json](evidence/switch-advisor-dec7-fix-regression.json).
- **Step 5 history.** The December 6 sessions at 17:11, 18:27 and 20:05 all informed fixes and were retired to development. [State machine tests](../tests/test_switch_state_machine.py)

</details>

### Status move tracking on Switch

**December 10, battle 3 · No actionable turn-four menu was visible.** The original audit inferred a missed decision from the gap in the [journal](../logs/switch_live/20261210_000021/events.jsonl). In the December 13 video review of `2026-12-10 00-23-35.mkv`, Registeel’s count reached one at 251–252 s. The game went straight to “Communicating…” at about 252.4–261.1 s, then Gengar withdrew. The log showed no usable moves for Raichu and Registeel followed by Struggle at about 284 and 291 s. A scan of the 779 frames from 250–263 s found no fight menu. Score this as a turn with no observed player choice. Test that the tracker advances counts, switches and faints without publishing a phantom command. Evaluate Iron Defense on turns two and three separately.

The tracker now sends per-occupant `perishN` events to the channel and shows counts in Switch Play. The [engine cases](../tests/selfplay/test_doubles_status_matchups.py) and [Switch reconstructions](../tests/test_switch_dec10_perish.py) check overlapping locks, Struggle, Shadow Tag and reopening switches after a faint. Varying the countdown alone leaves the deployed v3 input unchanged. The wider observation represents it, but the completed [training pilots](SELFPLAY.md#doubles-roadmap-for-encore-disable-and-perish-trap) fell short overall. Keep those observations available for experiments.

### Decide what to learn from Switch footage — completed Dec 6

Executed Steps 1–4 with deployed `state_machine_v1` and promoted `v2` (`40a0a7d39d5d` / `dca7f21449dc`) held fixed:

1. **3-tier corrected-input oracle replay (`scripts/run_switch_vision_oracle.py` → [switch-vision-oracle-v1.json](evidence/switch-vision-oracle-v1.json)):**
   - Evaluated **5 dev sessions / 6 battles / 34 video-verified decisions** (`live_b5_b6` 12, `live_b4` 7, `live_b7` 6, `live_b8` 4, `live_b9` 5) across `L0` raw CV → `L1` corrected visible cards/HP/species/field banner → `L2` corrected typed public events → `L3` video-supported board/menu oracle.
   - **Deployed `L0` reliability:** **34/34 (100%) usable first advice**, **0 redundant churn revisions**, **1 wrong revision** (`b8_d2`), CV p50/p95 `351.0 / 527.0 ms`, policy p50/p95 `3.63 / 4.71 ms`; live manual overrides logged: `0` in `01:04`, `4` actions / `2` turns in `03:37`, `0` in `10:24`.
   - **First-error attribution (`L0 → L1 → L2` Top-1 oracle matches `21 → 22 → 24` / 34):**
     - `L0_clean_match`: **21/34**
     - `L1_perception_crops` (pure pixel/card gain): **only 1/34** (`b7_d5` mid-turn forced-switch bench)
     - `L2_public_events_tracking`: **2/34** (`b8_d4` & `b8_d5` nicknamed Seed/boost/Trick Room events)
     - `L3_board_menu_reconciliation`: **10/34** (4 were fresh-entry `Fake Out` turns where `L0` rightly kept `Fake Out` legal vs stateless `L3`; the other 6 reflect accumulated battle history / menu reconciliation such as `00:50` T2 Psychic Terrain LOADING blindspot and `10:24` T2 `FORCE_SWITCH` stale opp HP — now fixed by `detect_party_opp_hp_percents()`).
2. **Targeted session-grouped visual crop experiment (`src/cv_bridge/hud_crop_classifier.py`, `scripts/run_switch_crop_experiment.py` → [switch-vision-crop-experiment-v1.json](evidence/switch-vision-crop-experiment-v1.json)):**
   - Trained a 3-class Battle-HUD Card Readability & Occupancy `TinyCropCNN` (`23,891` params, `0.49 ms` p95 CPU/crop) strictly on 4 earlier sessions (`cal_b1`, `cal_b2`, `live_b1`, `live_b2`: 434 crops), temperature-calibrated on a separate 5th session (`live_b3`: 173 crops, `90.75%` acc, `T=0.4962`, ECE `0.2135 → 0.0822`), keeping all evaluation sessions strictly out of crop generation, training, and calibration.
   - **Held-out downstream comparison (`live_b4`, `live_b7`, `live_b8` — 17 decisions, identical frozen tracker & v2 policy, `2.95 ms` p95 4-slot CNN overhead):**
     - Current rule reader: **`17/17` usable, `10/17` Top-1 (`7` wrong first), `1` wrong revision, `0` churn revisions**.
     - Learned `TinyCropCNN`: `16/17` usable, `9/17` Top-1 (`8` wrong first), `14` wrong revisions, `10` churn revisions (over-fired occlusion gates `20/33/74` times across the 3 sessions).
   - **Investment decision:** **`KEEP_CURRENT_RULE_EXTRACTOR_NO_PLAYER_VISIBLE_GAIN`**. Do not deploy `hud_card_cnn_v1.pt`; invest the next Switch iteration in **typed public-event normalization & state reconciliation** (deduped typed public events across popups & battle logs, reliable `PARTY_SCREEN` / Battle-Info weather & field cues so temporary heuristic guards like no-Snow `Aurora Veil` and `Fake Out` gating can eventually be removed safely).

## Next work

Record one untouched whole Singles session and score it with `scripts/score_switch_live_session.py`; its journal will carry exact `advice_status` events. In parallel, compare v3's switch-heavy Doubles lines offline against attacking alternatives with paired controls, and expand the Singles replacement tests to additional opponents and team families.
