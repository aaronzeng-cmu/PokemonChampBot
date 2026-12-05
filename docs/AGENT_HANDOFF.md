# PokemonChampBot handoff

For the full VGC self-play roadmap and milestone log, read [docs/selfplay/BUILD_PLAN.md](selfplay/BUILD_PLAN.md#current-position) and [.agent-docs/projects/self-play.md](../.agent-docs/projects/self-play.md) (index: [.agent-docs/CONTEXT.md](../.agent-docs/CONTEXT.md)). Historical pre-December self-play experiments and Battle Helper / Direct Reader records remain preserved below.

## Current Status & Live Runbook · 2026-12-05

- **Active regulation & simulator pin:** `CURRENT_REGULATION = "MD"` in [config/regulation.py](../config/regulation.py) (`gen9championsvgc2026regmd`, Showdown `fa76963`, PyPI `pikapro==0.3.0`). Always run Python/pytest with the `PokemonChampBot` Python 3.11 conda env (`C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe`).
- **Promoted default VGC model:** `cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt` (`NativeSlotPolicyV2`, `width=256`, `model_sha256 = dca7f21449dcd91d...`, **20.97M** cumulative games; beat `v1` `55.62%` / `+39.3 Elo` across `480` sealed 60-family Showdown games, `82.29%` vs `MDJointHeuristic` on `dev24`, `75.42%` on sealed-60). `config/selfplay/md_final_panel_v1.json` is now **spent**.
- **M-D test-time simultaneous search (OTS, qualified & wired):** [slot_v2_search.py](../src/doubles/selfplay/slot_v2_search.py) uses leak-free `default_training_point_prior()` (`8,484` Champions SP sets from `data/reg_md/md_train_roster_v2.json`) + `min_row_prob=0.02, min_value_gain=0.01, worst_case_weight=0.40, W=2, K=6, C=2`. Qualified across `960` 60-family OTS Showdown games (`57.08%` / `+49.6 Elo` vs `v2` greedy, `62.08%` / `+85.7 Elo` vs `v2` sampled, `77.50%` vs `MDJointHeuristic` matching greedy's `77.92%`, `0%` timeouts, `255 ms` p50 / `593 ms` p95 single-user GPU). Exposed in [ExhibitionService](../src/doubles/exhibition/service.py) as `md_tranche_v2_5m_85md_seed0_search` (`--search`; graceful fallback to `v2` policy on CTS / preview / forced switch / deadline).
- **Switch 1.3.0 live read-only shadow advisor (audited across 4 live Ranked battles):**
  - Core modules: [switch_live_advisor.py](../src/cv_bridge/switch_live_advisor.py), [perception.py](../src/cv_bridge/perception.py), [run_switch_live_advisor.py](../scripts/run_switch_live_advisor.py), [species_cls.pt](../src/cv_bridge/assets/species_cls.pt) (**420-class Reg M-D CNN**, `98.17%` val top-1, **80/80 = 100% at `1.00` conf** across all 6 Switch battles + Mega Froslass overlays incl. shiny `Latios` & `Indeedee-F`), [reg_md_team.txt](../teams/reg_md_team.txt), [web/switch_advisor/index.html](../web/switch_advisor/index.html).
  - Tracks Team Preview 6-mon enemy team + 1..4 own selections, active HP/faints/bench, Mega lock, Choice-item move lock, field banners (`X/5` counter-guarded), and clamped `[-6, +6]` stat boosts (`|-boost|`/`|-unboost|`: Weak Armor, Weakness Policy, Psychic Seed, Intimidate, Contrary, etc.). Strictly read-only (`no_input_shadow_only`).
- **Live run commands:**
  - Switch 1.3.0 live advisor (OBS Virtual Camera from UGREEN 25854 + dark HUD at `http://127.0.0.1:8788`):
    `scripts\start_switch_advisor.bat` (or `python scripts/run_switch_live_advisor.py --source obs --team teams/reg_md_team.txt`)
  - Offline Switch recording replay:
    `python scripts/run_switch_live_advisor.py --video "logs/switch_captures/<recording>.mkv" --video-fps 1.0 --no-web --log-dir tmp/switch-live-verify/run`
  - Web exhibition server (policy-only default, or add `--search` for OTS Bayesian matrix search):
    `python scripts/run_exhibition_server.py --open-browser` · `python scripts/run_exhibition_server.py --search --open-browser`
  - Fast verification suites:
    `python -m pytest tests/selfplay/test_slot_v2_search.py tests/test_switch_live_advisor.py tests/test_target_overlay_perception.py tests/test_species_recognizer.py tests/test_sprite_closed_set.py tests/test_perception_closed_set.py tests/test_perception_nameplate.py tests/test_perception_state_guards.py tests/test_hp_ocr.py tests/test_regulation.py -v`
    `python scripts/verify_exhibition_local.py --out tmp/exhibition-verify --device cpu`
- **Deferred next work:**
  1. **Deferred `v3` cluster training (hold until more M-D meta/teams mature):** Refresh competitive M-D teams -> seal fresh `config/selfplay/md_final_panel_v2.json` -> warm low-LR/low-entropy continuation from `v2` (`ppo_lr 4e-5 -> 5e-6`, `ent 0.002 -> 0.0005`) with 2–3 pinned historical anchors (`w256`, `v1`, `v2`), or wider `w384`/`w512` scale-up.
  2. **Exhibition polish & hosting:** Add a `policy` vs `search` model selector to `web/exhibition/index.html` and choose production host (Fly.io 2 GB + Volume vs Cloudflare Tunnel).
  3. **Singles M-D (`src/singles/`):** Reserve fresh Singles M-D families and train/evaluate Singles M-D policy ([singles handoff](../.agent-docs/projects/singles.md)).

## P3CD actor-visible search complete · 2026-11-25 (historical)

**Stop.** One 4-world, one-turn search per battle over open-sheet worlds built only from the searcher's information scored 46.53% versus 48.15% for P3BS across 864 fresh pairs. The change was −1.62 points (95% −7.69 to +4.66) at 1.15 s p95 per battle. A passive closure repeated all 862 searches and reproduced the decision after the play run failed in summary code. All 55 final families remain sealed. [P3CD result](selfplay/P3CD_ACTOR_VISIBLE_SEARCH.md)

## P3CC scheduled single override complete; reranking line closed · 2026-11-24

**No transfer.** P3CC applied the training-label law exactly: one override at a scheduled first, second or third move request. It used the ten-input ridge picked by zero-game nested family-held-out selection (+9.17 per root held out). Across 864 fresh development pairs it scored +0.12 points (95% −7.85 to +7.34), with 0.0, +0.7 and −0.3 by ordinal against predicted +5.2, +12.5 and +9.8. Across P3BZ, P3CA, P3CB and P3CC, root-label reranking gave +2.78, −7.29, +4.34 and +0.12, so the line is closed. Future strength work should change the training signal, opponents or actor-visible search. All 55 final families remain sealed. [P3CC result](selfplay/P3CC_SCHEDULED_SINGLE_OVERRIDE.md) · [Audit](../tmp/selfplay-p3cc-audit-01/run-manifest.json)

## P3CB single-window override complete · 2026-11-24

**Stop, but positive.** Keeping P3CA's sealed scorer and allowing one override per battle within the first three move requests scored 48.96% versus 44.62% for the P3BS parent across 576 fresh development pairs. The gain was +4.34 points (95% −4.17 to +12.62), positive in all three ancestries, at 36.8 ms p95 per battle. It missed the +5 and lower-bound gates. The every-request P3CA law had lost 7.29 points, so matching the label semantics reversed the sign. All 55 final families remain sealed. [P3CB result](selfplay/P3CB_SINGLE_WINDOW_OVERRIDE.md) · [Audit](../tmp/selfplay-p3cb-audit-01/run-manifest.json)

## P3CA joint-action value complete · 2026-11-24

**No-go for the joint-action value head.** Against the original heuristic in 288 fresh paired development contexts, the frozen scorer scored 42.01% versus 49.31% for the ordinary P3BS parent. The paired change was −7.29 points (95% interval −19.05 to +5.38), negative in all three ancestries, with p95 rule time 18.47 ms. It overrode 58% of move requests with a mean estimated gain of +14.8 points, against +5.28 held out at training roots, so its estimates were overconfident. The second-opponent comparison stayed closed. All 55 unexposed final families remain sealed. [P3CA result](selfplay/P3CA_JOINT_ACTION_VALUE_RESULT.md)

The held-choice pair-comparison repair (`p3ca-first-attempt-credit-v2`) landed first, with 169 targeted tests passing. Repaired calibration-05 matched sealed calibration-03 artifact for artifact. The three v3 jobs took 18 min 50 s and the passive audit reproduced the `stop` decision. Launch P3CA stages from Git Bash after sourcing `tmp/selfplay-p3ca-held-repair-01/launch-env.sh`. [Audit](../tmp/selfplay-p3ca-audit-01/run-manifest.json) · [Continuation](selfplay/CONTINUATION.md)

## P3BZ exact joint targeting complete · 2026-11-19

**No-go for the joint-targeting rule.** With frozen P3BS turn policies and common preview, it scored 47.57% versus 44.79% for the ordinary parent across 288 development pairs. The +2.78-point gain had a 95% interval of −6.58 to +13.04 and missed both score gates. The rule changed 165 battles and gained 4.85 points in those battles. Added overhead was 0.496 ms p95. The conditional second-opponent development test remained gated. [P3BZ result](selfplay/P3BZ_JOINT_TARGETING_RESULT.md)

The two v3 jobs completed 1,602 executions in 11 min 17 s. The audit reproduced receipts, the frozen thresholds and all scores. The next milestone should evaluate a candidate-conditioned value head over diverse legal joint actions with the typed actor frozen. All 55 final families remain sealed. [Audit](../tmp/selfplay-p3bz-audit-01/run-manifest.json) · [Continuation](selfplay/CONTINUATION.md)

## P3BY team preview with frozen turn policies complete · 2026-11-19

**No-go for the preview selector.** The training-only selector scored 52.08% versus 51.56% for the sampled parent, a paired +0.52 points (95% interval −15.00 to +13.89). It changed 68/96 development previews at 29.58 ms p95. The fixed lead promotion and unrestricted coverage choice lost points in every ancestry. Changing a reserve with the ordered leads fixed scored +0.52 points. An alternative changed at least one stream outcome in 74/96 contexts. The best observed order gained 25.00 points in hindsight, and cross-stream selection estimated +5.73 points with uncertainty spanning zero. [P3BY result](selfplay/P3BY_TEAM_PREVIEW_RESULT.md)

The two v3 jobs closed cleanly after 10 min 38 s combined, with 724 training games, 752 unique development games and six raw/cached controls. The complete report reconstructs the primary score row from the audited raw receipts. All 55 unexposed final families remain sealed. The next bounded comparison should isolate joint targeting. A read-only scan found a legal double-target versus split-target pair in 83/93 training episodes. [Report release](../tmp/selfplay-p3by-report-01/run-manifest.json) · [Continuation](selfplay/CONTINUATION.md)

## P3BX opponent-command averaging complete · 2026-11-19

**No-go for Protect PPO or confirmation.** Across 89 episode-disjoint reference cases, averaging plausible opposing commands reduced the label error estimate by 59%, with a paired 95% interval spanning zero. The three averaged-label fits reached 53.17–56.35% balanced accuracy on exact attack/Protect pairs. An actor-only ridge reached 68.25%. In 96 fixed-preview development pairs, Protect selections rose from 1/45 to 6/45, with a +1.04-point score gain (95% interval −16.67 to +26.19). [P3BX result](selfplay/P3BX_OPPONENT_COMMAND_RESULT.md)

Both audited v3 jobs closed cleanly after 46 min 38 s combined. The passive audit reconciled 6,992 label games, six raw/cached controls and six fitted optimizer and RNG lineages. The 55 unexposed final families remain sealed. The next bounded comparison isolates team preview with the three accepted P3BS turn policies frozen. [Audit](../tmp/selfplay-p3bx-audit-01/run-manifest.json) · [Continuation](selfplay/CONTINUATION.md)

## P3BW terminal Protect branches and fitting diagnosis complete

**No-go for repeated PPO or confirmation.** The 216 paired terminal cases estimated +3.47 points for Protect (95% interval [−8.78, +15.25]). Training contained 24 favorable and 14 costly cases, below the costly-case support floor. All three actors learned about 20% Protect mass on the concentrated fit set. The matched rank objective improved held-out AUC and raised mean Protect mass to 5.99–11.32%, with 50.00–54.55% balanced accuracy on the exact held-out pairs. The next decision concerns terminal labels averaged over plausible opposing commands at the fork and conditional-choice calibration. The 55 eligible unexposed final families remain sealed. [P3BW result](selfplay/P3BW_TACTICAL_POLICY_RESULT.md)

The v3 branch job completed all 864 plus six raw/cached controls, then failed strict statistics serialization on an undefined owned-family mean. The failure and original source are preserved. Passive reconciliation audited all stored games and corrected the report without replay. The separate v3 fitting job passed end to end with 1,152 matched fit steps and six audited endpoints. 93 targeted tests passed. [Closure](../tmp/selfplay-p3bw-close-01/run-manifest.json)

## P3BV Protect and PPO development pilot complete · 2026-11-18

**No-go for confirmation.** The low-HP Protect teacher adjustment raised eligible action mass by less than 0.001 percentage points after PPO, with zero eligible Protect selections in 56 post-PPO states. PPO added 1.04 points over the adjusted post-fit checkpoint across 96 matched development contexts (95% interval [0.00, +8.33]). The pilot used one 64-game PPO batch and two optimizer steps per arm across three accepted P3BS ancestries. A metadata-only recount found 55 eligible unexposed final families. [Decision and diagnosis](selfplay/P3BV_DEFENSIVE_PPO_PILOT.md)

The new `scripts/selfplay_defensive_pilot.py` chain passed with package-02 v3 at the outer, worker and cold boundaries. CUDA completed 576 diagnostic training games, 576 development games, 64 exact cold replays and eight parity games in 17 min 7.6 s. Held Imprison correction parity, all artifact hashes, process-tree exit, released power holds and receipt-inclusive storage reconciled. [Exact plan](../tmp/selfplay-p3bv-pilot-01/basis/run-manifest.json) · [Passive accounting](../tmp/selfplay-p3bv-pilot-audit-01/run-manifest.json)

## Self-play milestone handoff — 2026-11-18

The current self-play state and next-agent instructions are consolidated in [the P3BU milestone handoff](C:/Projects/Fun/PokemonChampBot/docs/selfplay/milestones/2026-11-18-p3bu/README.md). P3BU repair/review is already complete; P3BT remains failed with provisional scientific evidence; P3BS is the latest accepted useful-learning result. Native3/reference32, competitive strength unmeasured. No new campaign authorization. Read this milestone before any older self-play running/launch/preparation entries. Other project work and historical records below remain preserved.

## Battle helper and live bridge

Showdex-inspired implementation checkpoint (2026-10-10): **Phases 0–2 complete**
in `docs/SHOWDEX_INSPIRED_IMPLEMENTATION_PLAN.md`; awaiting the user's requested
check-in before Phase 3. Existing unrelated uncommitted work was preserved.

Phase 2 adds Normal hit / Critical hit inspection to outgoing/incoming details,
using actual engine-returned distributions. It shows grouped rolls, HP/percentage
ranges, actual counts, and exact/best/worst HP-aware conditional KO fractions.
Critical fractions explicitly assume a connecting critical hit; they are not
critical-hit probabilities. Selected-candidate fractions stay separate from
cross-candidate ranges; unavailable, status, immune, unsupported, and multi-hit
cases remain explicit. Arrow-key toggling and Copy preserve the observed board,
normal grid/overlay, engine request count, gate revision, and receipt. Updating
retains old distributions; critical-only changes refresh even without a receipt.
All ten languages are covered, without overriding the Normal type name.
Phase 2 validation: **237 affected tests passed in 56.18 s**; final UI/receipt
group **126 passed in 14.44 s**, zero failures/skips (overlapping runs).
Real Singles/Doubles tests prove critical bypass of negative attack stages,
positive defense stages, and Light Screen. Offline visual QA generated 32
localized normal/critical companion/detail pairs and two overlays at 420 px.
`scripts/capture_calculation_receipts_ui.py --compare-hits --out tmp/showdex-phase2-ui`
reproduces those captures. Warm numerical/engine/dex hashes match Phase 1;
service medians snow 192.89 ms, Singles 9.81 ms, Doubles 173.59 ms. These are
offline repeated-board timings, not screen-paint guarantees. Detailed commands,
artifacts, and limits are in the plan's Phase 2 evidence. Phases 3–5 remain pending.

Phase 1 foundations:
Outgoing/incoming calculation details now use immutable pinned receipts with
observed/effective/delivery identities, actual engine/provider/dex hashes,
normal/critical responses, candidate HP intervals, and explicit assumptions.
Copy includes the receipt ID; local JSON export can replay selected results and
envelopes without current metadata. Enter opens incoming details; Space remains
Freeze. New captions are translated across all ten supported UI languages.

Live-only recording defaults on under `user_root()/calculation_receipts` and
can be disabled in View. It uses a background writer, 10 MiB/seven-day retention
on writes, eight waiting jobs/2 MiB queue budget, and atomic files capped at 1 MiB.
Only accepted controller deliveries are recorded; consecutive duplicates are
suppressed, A → B → A and source changes are preserved, and Updating retains the
old receipt. Replay/self-check automatic disk recording stays off; explicit
export works. Status/counters expose failures and drops. Capture/write failures
preserve valid analysis. Receipts exclude private/free-text diagnostics and stay
outside upload scanners. Modifier traces and total multi-hit damage remain
explicitly unavailable; replay requires the matching local engine content.

Phase 1 validation: full battle-helper group **1,078 passed in 90.38 s**, final affected
group **158 passed in 46.70 s**, and final receipt module **29 passed in 3.06 s**;
zero failures/skips in those runs. These successive run counts overlap. Real Node
engine and offscreen Qt executed. Python 3.11.15/Node v24.13.1 remain available;
local asyncio socket initialization still needs outside-sandbox offline tests.
`scripts/capture_calculation_receipts_ui.py` captured 16 localized outgoing/incoming
companion/detail pairs and two overlays at 420 px companion width. Warm service
medians changed snow 167.63 → 187.12 ms, Singles 8.41 → 9.94 ms, Doubles
165.89 → 177.02 ms; exact input/dex/numerical hashes match the Phase 0 baseline.
These are repeated offline board timings, not screen-paint measurements.
The plan records commands, evidence, and limits; local artifacts are under
ignored `tmp/showdex-phase*` paths. No emulator attach,
upload behavior change, deployment, or portable build occurred; clean-build
preparation remains paused. Manual Windows DPI/live click-through remains untested.

Helper language support (2026-10-01): **Helper → Language / 语言** now offers all ten
Champions languages: English, 简体中文, 繁體中文, 日本語, Français, Deutsch, Italiano,
Español (España), 한국어, and Español (Latinoamérica). The common `desktop.json`
preference switches Qt captions/public names and game-text interpretation together
in both profiles. CLI codes: `en|zh-Hans|zh-Hant|ja|fr|de|it|es|ko|es-419`.
`battle_helper/localization.py` owns preferences and independent offline PokeAPI
name tables joined by numeric IDs at pinned revision
`bc92d3b6029ef1abe9e7ad424c400b338f3c11fe`. Chinese names are never inferred by
script conversion (死神棺, 謎擬Ｑ, 仆斬 remain exact); Japanese retains sourced kana
aliases and full-width names. Latin American Spanish uses the separate language-14
table: Thunderbolt is Atactrueno there, Rayo in Spain. All species tables contain
1,025 entries; item/move coverage differs by upstream locale. Missing names stay
English for display and unresolved for localized detection.

`cv_bridge/game_language.py` dispatches Chinese scaffolding, the Japanese module,
or `international_game_language.py` with authored per-locale grammar JSON under
helper resources. The latter handles exact public names, articles/opponent
markers, Korean particles, send-outs/withdrawals, moves, stat/status changes,
popups, weather/terrain, screens/Tailwind/Trick Room, explicit Mega forms and
completed results. Nicknames, unknown words, unqualified forms and confirmation
questions remain unresolved. Raw journals, numeric identities/form/format evidence
and editable team/report inputs retain their existing contracts. Language changes
replace the interpreter/follower and bump source generation; recording continues.
Paired exports parse all languages independently of UI preference and redact
recognized trainer prefixes before machine parsing; conflicting interpretations
stay unresolved. All nine localized UI catalogs cover 411 captions with preserved
placeholders. Windows fonts: YaHei (Simplified), JhengHei (Traditional), Yu
Gothic/Meiryo (Japanese), Malgun Gothic (Korean), Segoe UI (Latin). English fallback
remains for uncommon diagnostics and untranslated long descriptions.

The six new locales' main windows and compact overlays were inspected using the
recorded snow-board fixture. Focused tests passed per locale; the complete
helper/parser/direct regression group passed **1,428 tests**, including **290**
checks for the six new locales and live-follower switching across all languages.
Localized grammar fixtures are synthetic. Live initial-pair/switch/popup/end
wording validation and a fresh portable ZIP remain pending. No emulator was
attached and no new clean build was prepared. See `docs/HELPER_LANGUAGES.md`.

Gholdengo Speed fix (2026-10-05): session `20261005_212629_d4ae944f`
captures Shadow Ball at 7517 before Pelipper's Weather Ball at 7609 on native
turn 3, with equal priority, no Tailwind/Trick Room/paralysis, and own Speed 128.
The trusted order fact reached the helper, but the Pikalytics fallback candidates
had no spreads, so the closed-candidate posterior skipped it and displayed the
engine's zero-investment default Speed 104. `SpeedService` now uses legal
Champions investment/nature intervals for incomplete opposing spreads under
ordinary known Speed modifiers, then clips those intervals with trusted order
evidence. More complex unmodelled Speed modifiers leave the incomplete profile
unavailable instead of falsely exact. Complete-set joint posterior filtering is
preserved; broad interval inference does not invent a spread for damage contexts.
The shared UI labels this as **Spread unknown · observed move order**.

Real worker replay: Gholdengo starts at 93–149, narrows to **128–149** at 7609,
and stays there after Tailwind at 8105 while Pelipper becomes **256**. Life Orb
was publicly observed, so no Choice Scarf is assumed for that range. Move order
can include a tied Speed, hence 128 is allowed. Regression checks cover the
missing-spread fallback, later own Tailwind, untrusted evidence, Quick Claw,
and a complex Speed modifier. All 1,249 tests in the helper/parser/direct
regression group passed (plus the final 30 focused Speed tests after diagnostic
refinement). Restart either source helper profile to load the fix. Clean-build
preparation remains paused.

Volcarona threat investigation (2026-10-03): session
`20261003_115332_0d5231f5` records Quiver Dance at 4538/4562, Grassy Seed's
Defense boost at 4834/4853, and a second Quiver Dance at 7723/7753. Native
observations, helper packets and materialized snapshots retain +1 Def and
+2 SpA/SpD/Spe. The real analysis worker's Weather Ball threat uses these
stages: with the current cached Modest 32-SpA Charizard-Mega-Y candidate and
recorded sun, +1 SpD gives 58.6–69.6%; +2 gives 43.6–51.9%; zero stages gives
86.7–102.8%. Thus the reported >60% is compatible with the first boost and
does not establish ignored stages. At 7756 the second boost reaches the native
UI graph, 1.55 seconds before Weather Ball's subtitle; live rendered values
and original selected candidates are not journaled. The actual Weather Ball
reduces HP 124 → 57 (67/181, 37.0%), so the assumed opposing spread remains an
estimate. No production calculation change was needed. Added an engine-backed
incoming/UI regression for stages 0/1/2, including same-sequence board identity;
all 53 analysis/request/widget tests passed. Clean-build preparation stays paused.

Bench replacement preview (2026-10-01): both source helper profiles now show
per-slot bench selectors above Effective Speed only during a confirmed forced
switch menu. Empty startup slots and faints before the menu opens no longer
trigger it. The direct source joins active, settled native switch timing 2 to a
fainted outgoing occupant; timing 3 requires a corroborating own pivot-move
subtitle (e.g. Flip Turn). It exports `replacement_slots` and corrects the
helper phase to `force_switch`, since the clone can retain move/target phase.
PlayerPokePos remains undecoded: the October 1 log uses the same code for A and
B. Inactive/animating/voluntary menus, closed menus, actual send-outs and changed
native occupants clear the hint. The hint does not grant policy/tap authority.
Selection overlays an
immutable calculation snapshot, selects the replacement in Damage/Threats, and
marks board chips, Speed provenance and the header as a hypothetical preview.
The observed reader state and journal stay unchanged. Observed living actives,
known faints, and Pokémon outside a known brought roster are excluded; otherwise
the UI explicitly warns that saved-roster choices may include Pokémon not
brought. Singles has one selector; doubles prevents duplicate placement and
allows two simultaneous replacement previews. Return to observed field resets
it. New matches/sources and actual send-outs validate and clear old selections.
Frozen controls disable; unfreezing restores the original UI frame immediately
while a fresh request runs.

This is a comparison on current field conditions, not a simulation of entry
abilities or hazards. HP/status use available roster data, so unseen bench state
can still default to the pasted team. Switch placement clears prior move-order
evidence, stat boosts and temporary volatiles. World-pending and missing-opponent
advice gates remain enforced. `src/battle_helper/switch_preview.py` owns the pure
overlay; UI request/controller/worker/presentation share that frame.

Validation: newest session `20261001_151135_dbcd11ce` exercises initial loading,
voluntary menus, Flip Turn from B (4678), Salamence's KO replacement in A
(8475–8704), and Flip Turn from A (9430). Local replay checks the menu hints,
correct slots, preview labels, immutable observed board, and clearing after each
replacement. Regression fixtures run native decoding through the policy source
and cover inactive/animating/voluntary menus and stale phases. All 855 tests in
the helper/parser/policy/observation/preview regression group passed, along with
12 recorded checkpoints using live-style per-row latching and coalesced packets.
No live attach or
clean build was started. A short development-PC live check remains; clean-build
preparation is still paused.

Development live feedback (2026-10-01): the user exercised validation steps 1–3
through two live battles, reconnect, and another launch. The shared source now
allows team import and saved-team edits while connected; validated imports use
atomic replacement, and subsequent packets re-match the team without restarting
the reader. Forfeit confirmation text no longer freezes the board: the explicit
completed result ends it. Temporary UI absence after entering a battle also
does not infer an outcome. Female Indeedee's exact public preview tuple
`(876, 1, 1)` is reviewed against the matching build, with explicit user visual
confirmation of the second battle and the same tuple in both recorded previews.
Unknown tuples remain unresolved; no screenshot evidence is claimed.

Step 4 was checked locally against `logs/direct_reader/20261001_102701_7e9ff214`:
13,956 consecutive rows, ready=true/failed=false/exit=0, one 240,920-byte
`events.jsonl.xz` spanning both battles. Corrected replay has 285 compact steps;
all 279 steps from the preferred start materialize with intact integrity.
Battle ends are sequences 6063 and 13469, after actual forfeit results. The
picker now starts in the working root's `logs/direct_reader`; one journal per
reader session can contain multiple battles. This source run is stored in the
repository, rather than the portable app's LocalAppData directory.

Second-battle Close Combat occurred at sequence 11299; the first subsequent
Indeedee HUD sample shows 7% HP at 11335, consistent with roughly 93% damage
from a full switch-in. Unresolved form allowed a male low-bulk candidate
(174–205 damage against 137 HP, 127–150%). With the reviewed female form, a
comparison using 32 HP points, 0 Def points, neutral Defense nature gives
153–181 against 177 HP (86–102%). A bulky female meta spread gives 58–68%.
Exact opposing stats and the original UI-selected candidate are not recorded,
so this does not establish its spread or justify changing the default prior.
The broad helper/parser/policy/preview regression group passed 755 tests;
the local-team-dependent unslotted test now uses an explicit temporary paste.
These feedback fixes still need a short source live check. Both developer
profiles share them; clean-build preparation remains paused.

Pre-build feature checklist status (2026-10-01): items 8, 10, 11, 12, and 13
are implemented in the shared source helper. A single **Paste my team…** action
saves new teams in a shared pool for both formats, preserving replaced imports
in `teams/history/imported`. Format-specific pastes and histories remain
available. New imports wait for party evidence; ambiguous party matches stay
unresolved (8). Portable relaunch and metadata scheduling include shared imports.
Reviewed native preview tuples cover the agreed common forms without the helper's
OCR/icon path (10). The validated initial class scan now takes about 3.4–3.9 s
on this development PC (11). Compact replay has battle/message navigation and
was exercised on the earlier clean-PC recording (12). Paired parsed-log sharing
has recipient-bound opt-in, bounded export, receipts, and a disabled staging
Worker (13). This pass also rejected a boolean opt-in timestamp that otherwise
could have treated old recordings as newly eligible. The complete helper Python
suite passed 520 tests; nine Worker tests passed; a local Worker accepted and
deduplicated a synthetic upload. Source changes since the last private ZIP have
not had clean-PC live/replay validation. The requested clean-build pause remains
in effect. The separate release gates are in `docs/BATTLE_HELPER_RELEASE_PLAN.md`.

Upload feature readiness review (2026-10-01): the existing schema-v2 paired
parsed battle-text export and staged Worker validator were checked together
using a local finished compact recording: 122 pairs, 1,349 compressed bytes,
9,511 expanded bytes; no request was sent. Eight local recordings exported to
774–2,007 bytes each. Wrapped game subtitles are normalized into one safe line
before parsing and redaction; seven of eight samples no longer mark truncation,
and one reaches the deliberate 256-message cap. The desktop sharing prompt and
setup disclosure now state
that only new finished recordings are eligible, identify both text forms and the
8 KiB cap, and warn that names/team choices can still identify a match. The
automatic queue now skips a recording that disappears during its background
eligibility check. The adjacent Python suite passed 107 tests; Worker tests passed
9. The bundled server URL remains blank and the Worker configuration still has
`ENABLE_BATTLE_LOGS=false`; live deployment state was not rechecked. Public
operator/privacy/deletion terms and live upload validation are
still pending; no clean build was prepared.

Developer-helper parity and startup scan improvement (2026-10-01): both source launchers,
`scripts/run_battle_helper.py` and `scripts/run_battle_helper_lean.py`, enter the
same `src/battle_helper/cli.py`, UI/controller, direct journal ingress, saved-team
selection, and native preview pipeline. Their profile setting only controls
diagnostic recording and separate UI preferences. Both source live launches pass
`--preview-identities`; the lean path also passes `--helper-only`. The shared
launch/feature regression group passed 94 tests in the `PokemonChampBot` env, and
both entry points produced identical advice on the recorded snow board. No code
fork or developer-only feature patch is needed. The initial class scan now
groups the 24 reviewed class targets by the high five bytes of their namespace
pointers, then checks each full namespace pointer, exact name pointer, and class
self-pointer over the complete memory range. On this PC that is one scan pattern
instead of 24. Local live helper-only runs reduced script-start-to-text-ready
from 44.38 s (24 patterns) to 5.45/5.90 s (one pattern); all 24 initial classes
matched, with zero scan errors in the first optimized run. This is a local
startup result, not a clean-PC startup promise. See
`docs/battle_helper_performance.md`.
Clean-build preparation remains on hold.

Native preview feature pass (2026-10-01): development session
`20260930_223718_bbd7adf3` completed cleanly with one settled six-slot public
opponent preview candidate at sequence 2690 and matching frames 000031/000032.
The reviewed table now includes exact tuples for male Indeedee, Heat Rotom,
Hisuian Goodra, male Basculegion, and Alolan Ninetales; regular Raichu was
already reviewed. Real-journal packet reconstruction yielded 935 native-reviewed preview/battle
packets covering all six forms. Source helper launches now enable guarded
native preview identities. The screenshot matcher and its image dependencies
were removed from the helper path and future package inputs; unknown tuples
remain unresolved. The 538-test helper suite, 121-test reader/policy suite,
source portable self-check, 21-package runtime-lock comparison, synthetic
verified-format board adapters, and local live-follow simulation through
sequence 4008 passed. This private battle did not produce verified ranked
format or opponent active slots, so its direct-journal UI replay is unavailable.
No new helper attach or clean ZIP was built; the last live recording used the
diagnostic reader. See `docs/PREVIEW_IDENTITY_CAPTURE.md`.

Feature pass before clean build (2026-09-30): saved-team matching now searches
separate Singles and Doubles histories; replacing a Singles paste archives it
under `teams/history/singles`. A named partial party that fits multiple distinct
saved rosters is left unresolved instead of borrowing the newest team's spread.
The helper source label shows the selected saved team or `team unresolved`; the
current team is marked pending until party evidence arrives. Direct journal
replay now offers jumps to battle boundaries and parsed move/send-out/faint/Mega
messages, using compact-step indexes. A real clean-PC recording still has 173
compact steps, 34 bookmarks, one correctly labeled battle start, and verified
snapshots at all post-start bookmarks. The native
preview summary now reads finished XZ journals and flags exact unreviewed
numeric tuples for screenshot review. No mapping was inferred or promoted, no
normal-helper native probe was enabled, and no clean ZIP was built. Startup
optimization still needs the other-PC sampler; upload service enablement still
needs the separate privacy/retention decision. Focused and adjacent tests passed (227).

Feature review before clean build (2026-09-30): user is considering improved
saved-team selection, targeted native preview form coverage for
common current-regulation forms, startup-scan improvements after measurement,
better replay navigation, and enabling the optional bug-report/battle-log
service. They want an explanation of direct upstream metadata before deciding.
The lean ZIP already excludes text OCR; its optional preview icon recognizer
still bundles image-processing dependencies. Native preview identities remain
opt-in and review-bound, so partial coverage must leave unknown forms unresolved
rather than guessing. Item 8 is partly implemented already: the adapter selects
the saved Singles file for a verified Singles battle and matches recent Doubles
pastes by observed party. Import still asks Singles/Doubles because the pasted
export has no reliable format marker, and multiple-team routing/selection feedback
can be improved. Do not start clean-build work until feature scope is agreed.

Private-alpha validation before clean build (2026-09-30): user asked to finish
recovery and performance checks, then stop before preparing a clean build so
requested features can be reviewed. The existing portable, live-session,
runtime-profile, and direct-ingress checks passed (73 tests). A read-only
PowerShell process/journal sampler and clean-PC test sequence are in
`scripts/measure_helper_session.ps1` and
`docs/HELPER_PRIVATE_ALPHA_VALIDATION.md`. The sampler passed parser and
one-sample smoke checks; this sandbox denied CIM process-tree inspection, so
its helper-only fallback ran. Live two-battle, second-launch, reconnect,
update/rollback, and whole-session CPU/memory checks remain for the other PC.
No new build was prepared. The latest clean-PC active journal represented
40,926,404 uncompressed bytes and closed to 163,872 XZ bytes.

Clean-PC compact replay validation (2026-09-30): user tested the
`compact-replay` ZIP on another PC and reported live battle and replay looked
good. Session `20260930_213856_941de374` identifies the exact released build
(`e8d5230bff7172d7617584d4d35fa411e9779fb2a4a2fb83b84947cb677897c8`).
It is one Doubles match with waiting → preview → battle → ended transitions.
The reader completed ready=true/failed=false/exit=0; 8451 event sequences are
contiguous, with no error, overflow, gap, or integrity-failure events. The
finished folder is 167120 bytes (~163 KiB), including a 163872-byte XZ journal
and no duplicated capture script. Raw helper replay has 6778 packets; the
compact UI replay has 173 steps. The preferred start is step 4, and all 169
steps from there through the end produce connected, integrity-okay snapshots.
The two optional preview icon checks returned empty form hints. Native battle
data and parsed text still covered 18 moves and the match end. This validates
the clean-PC live/replay gate for the private build; broader public release
gates remain as documented.

Clean-PC replay and size review (2026-09-30): user-provided
`20260929_230020_a5195e0a` is a healthy Singles capture: 6455 contiguous rows,
ready=true/failed=false/exit=0, and no error/gap/overflow. It includes 7 parsed
move announcements, 4 faints, and other battle events. The finished folder is
398579 bytes: 114784-byte XZ journal, 280785-byte duplicated capture script,
and small metadata. Raw helper replay yielded 5249 packets, chiefly repeated
polls; only 45 state/blocker transitions. Product replay now keeps state
changes and parsed battle messages, skips clean shutdown packets, and opens
this sample at the first verified battle state. It has 61 replay steps; all
from the preferred start through the end build valid snapshots. Helper-only
recordings now omit `capture_source.js`, so this sample's equivalent finished
folder would be 117794 bytes. The active raw journal can still be larger until
reader shutdown. The expanded focused suite passed (146 tests). The private
ZIP is `dist/PokemonChampHelper-0.1.0a1-compact-replay-windows-x64.zip`
(SHA-256 `6da492cd4ad5dbce2d6da7ac059a4d4525557b4c97660f4087eee301a868abac`).
Fresh extraction passed frozen engine, UI, and supplied-journal self-checks.
Live validation of this build on the clean PC is reported above.

Clean-PC replay diagnostic (2026-09-30): user-provided session
`20260929_212927_223f59a3` is intact (681 continuous event sequences,
reader ready=true/failed=false/exit=0, 12 KiB compressed journal). The only
`battle_end` text was discovered as *initial* text 80.4 seconds after
attachment, before `ready` at 82.2 seconds; its actual event time is unknown.
Initial HUD/UI probes reported `Missing BattleUIHub`; no battle
UI graph, move or switch text, or verified-format helper packet was captured.
World snapshots began at 122.9 seconds and held turn 7, possibly retained from
an earlier match. This recording does not establish whether the user's reported
match ended during scanning or was in another session. Opening at replay packet zero misleadingly showed
"integrity lost" because `format_unverified` is a critical blocker. Replay now
rejects recordings with no verified battle packets using an actionable error;
for valid recordings it starts at the first verified battle packet. The setup
guide now says to wait for the status to read connected before starting a
battle. This is missing battle coverage, not XZ corruption. The new private ZIP is
`dist/PokemonChampHelper-0.1.0a1-replay-diagnostic-windows-x64.zip`
(SHA-256 `2543f97ec2b41384d09356192ba737383ca7ab654a85415115bd81a3a6c25c1d`).
Fresh extraction passed frozen engine and UI self-checks. Clean-PC live
validation of this replay fix is still pending.

Preview capture success (2026-09-29): `20260929_174436_963af71e` completed
cleanly. Sequence 1592 matches frame 000031 for Staraptor, Garchomp, female
Gengar, Meowscarada, Primarina, and regular Raichu. All are base form 0. Six exact
species/form/gender tuples are now in the build-bound review table; no alternate
form or unobserved gender is inferred. Replay retained the six hints into 555
battle-stage packets, then cleared on detach. The first real field layout confirms
UIViewData is inline and PersonalId/FormNo/Gender are signed Int32. Removed the
unnecessary PokemonGender-class scan and fixed double generation increments
after initial layout errors. No alpha distribution artifact was changed. Regional
form mapping and production dependency removal remain pending further evidence.

Preview probe correction (2026-09-29): recording `20260929_111554_e3aa77c7`
finished cleanly but captured zero native preview identities. Sequence 956 rejected
the assumed SelectionItem parent. Installed metadata proves SelectionEnemyItem
inherits EnemyItemBase; the probe now uses its _pokemonData reference and verifies
collection membership instead of nonexistent Name/_manager fields. New FieldInfo-
only diagnostics describe the allowed identity fields without expanding records.
The native review table remains empty pending another capture; alpha artifacts
are untouched. See [preview capture instructions](PREVIEW_IDENTITY_CAPTURE.md).

Clean-PC setup follow-up (2026-09-29, source changes; portable ZIP not rebuilt
or live-tested yet): `docs/HELPER_CLEAN_PC_SETUP.md` is now a short user guide,
with diagnostic commands in `HELPER_CLEAN_PC_TROUBLESHOOTING.md`. The desktop
helper searches common LDPlayer locations across drives, lets users browse for
`adb.exe`, and probes connected emulator instances for the running Champions
process instead of asking for a serial. The Saved teams dialog reviews,
replaces, or removes per-format team pastes; removal archives the current paste
first. A scan timeout now has a specific recovery message. A helper-only reader
compresses the journal to `events.jsonl.xz` after it closes, preserving replay,
log sharing, and retention; live follow still uses the raw journal. Lean preview
recognition no longer saves PNGs. On the clean-PC sample, this would reduce the
finished session from ~36 MiB including screenshots to ~438 KiB. This is an
observed sample, not a guaranteed cap. Team import still asks for Singles or
Doubles because a plain export has no reliable format marker; automatic
battle-driven team routing and memory-scan speed work remain future tasks.
The new private ZIP is
`dist/PokemonChampHelper-0.1.0a1-clean-pc-followup-windows-x64.zip`
(SHA-256 `798957121d91dbce59ffffd1ffdfcca2aa41e5938d45eaa5b3b91673642b6af3`).
It contains both setup documents; a fresh extraction passed frozen engine and
UI self-checks, and 242 targeted source tests passed. Repeat the clean-PC live
test before calling these release changes verified.

Clean-PC private-alpha diagnostic (2026-09-28): On LDPlayer 14.0.27.20,
ADB listed `emulator-5554`, root returned `uid=0`, and Champions had a PID.
The first reader failure was `storage_limit` with only 0.13 GiB free on the
recordings drive (`C:`). After the user freed it to 5.98 GiB, a fresh session
failed before `ready` with agent `error: Scan deadline exceeded`; the fixed
45-second `memory-battle` scan window was reached. The old ZIP's generic
"disconnected" popup masked both causes. Source now prechecks free space,
records the exact storage cause, prioritizes storage/agent errors over cleanup
detaches, allows up to 120 seconds per battle scan and 270 seconds for the
launcher, and writes ten-second `scan_progress` rows. The private diagnostic
ZIP is `dist/PokemonChampHelper-0.1.0a1-scan-diagnostic-windows-x64.zip`
(SHA-256 `ae6c45ae8b06ab4afbfaa17e198c1e4949ed3e4716b88eb59c9510f74355a541`).
It passed 56 focused Python tests, JS syntax check, manifest/source checks,
and freshly extracted frozen engine/UI self-checks. The prior ZIP is preserved
under `tmp/helper-release/pre-scan-timeout-build`. The user subsequently
supplied a clean-PC session from that build: `20260928_235030_4ff605ee`. It
reached `ready`, ended with `failed=false` and exit code 0 after operator stop,
and recorded a live Singles battle. Its 31 MiB journal has contiguous sequence
numbers and no reader error/overflow rows. Thus the scan-timeout fix has passed
one clean-PC live recording; broader release validation remains outstanding.
In that battle, Mega Metagross used Grass Knot under Grassy Terrain against
Swampert. HUD HP fell from 100% to 20% before Sitrus Berry and terrain healing.
Offline replay with the local Singles cache modeled Grass Knot at 80 BP and 4x
effectiveness. The most frequent selected spread predicted 117.5–140.1%, while
a 32 HP / 32 SpD candidate predicted 77.3–92.8%, consistent with the hit. This
is a candidate-prior limitation, not evidence of a damage-formula fault. The
same replay carried persistent `contradictory_battle_slot_evidence` /
`stable_battle_slot_mapping_unavailable` tracker blockers even though the HUD
resolved both Singles actives; investigate that separately before release.

Preview-only identity probe (2026-09-28): `record_direct_battle.ps1
-PreviewIdentities` opts into a separately gated public preview reader. Native
values remain unpromoted until screenshot review; the review table starts empty.
The reviewed cache feeds the existing form-hint contract in live and replay.
The alpha ZIP/build and normal icon fallback are preserved while live validation
is pending. See [capture instructions](PREVIEW_IDENTITY_CAPTURE.md).

Portable helper follow-up (2026-09-27): the team importer now accepts pasted
Champions exports, normalizes clipboard line endings/blank separators/EV label
case, validates species and Champions point caps before saving, and reads its
own live team with an explicit Champions point system. The user's six-member
Singles paste had six valid 66-point spreads; the prior "assumed" confirmation
was an ambiguous generic parser warning, while the live snapshot used
`own_team_profile` stats. Fresh portable launches show setup actions; later
launches with a saved team use the existing asynchronous read-only auto-connect
and retry path. `docs/HELPER_PORTABLE.md` describes the flow.
The first-run setup now keys only on its saved setup flag, so an existing team
cannot hide it. Setup offers upload consent when a server is configured; the
unconfigured private build leaves it disabled. A permanent LDPlayer notice
shows connection state, and the Connect menu explains an in-progress attempt.
The updated ZIP passed checksum, manifest, fresh-extraction offline engine/UI
checks, and 481 helper tests with 2 skips. Live connection remains unverified.

The 2026-09-27 Singles session's native Psychic Terrain changed from one turn
to absent at reader sequence 4583. The snapshot fingerprint changed with it.
A later no-terrain Cinderace/Libero/Life Orb versus Azumarill Zen Headbutt
calculated 62–74%; adding terrain to the same saved board yielded 81–96%.
The terrain bonus was removed; Psychic typing remained. A regression test now
checks this behavior, and numeric damage details state the terrain included in
the calculation. The recording's reader summary exited 0 after operator stop.
Its initial waiting/preview packets were fail-closed for unverified format or
world graph, and three final invalidation packets accompanied shutdown. No
additional battle-phase fail-closed span was found. This was an offline replay,
not a live on-screen verification.
The 2026-09-27 portable ZIP passed SHA-256 verification and fresh-extraction
offline engine, three-packet journal, and offscreen UI checks. The focused helper
suite passed 497 tests with 2 skips. A clean-machine live LDPlayer check remains.

Cloudflare staging update (2026-09-26): `server/helper-api` implements the
client's bug-report endpoint with D1 storage, SHA-256 retry deduplication,
request limits, and 30-day cleanup. It is deployed to
`pokemonchamp-helper-staging.aaronzengsd.workers.dev`. The battle-log endpoint
now accepts only compact schema v2 paired parsed text and machine-readable
lines, capped at 8 KiB compressed, and stores canonical JSON in private R2
with seven-day expiry. It passed controlled staging checks with one and 256
pairs, then was redeployed with
`ENABLE_BATTLE_LOGS=false`. Do not enable it for public uploads yet. The
informational site is staged at
`pokemonchamp-helper-site-staging.aaronzengsd.workers.dev`. The release's
server URL stays blank. See [server README](../server/helper-api/README.md),
[site README](../server/helper-site/README.md), and
[network/upload contract](HELPER_HOSTED_API.md).
The former broad schema v1 accepted 100, 5,000, and 20,000 synthetic events
(up to 5.8 MB expanded), but dense 28.3 MB and 42.5 MB probes hit Cloudflare
`exceededCpu`. It has been replaced and is rejected by the current service.
Three recent real recordings exported locally to 787–1,385 bytes in schema v2;
no private recording was sent to staging. The portable ZIP was rebuilt with
schema v2 and passed its checksum and offline analysis/UI checks after fresh
extraction. Public uploads remain off pending service terms and release
validation.
Remote staging smoke checks stored two synthetic reports once each, including
one from the real Python helper client. That check exposed a Windows certificate
store failure; the helper's hosted transport now uses the same certifi-backed
TLS context as direct upstream metadata. Focused Python tests passed 37/37.

Direct helper metadata update (2026-09-26): Singles and Doubles usage/spread
metadata now comes from the Pokémon Champions Battle Data HTTPS API through
`upstream_data.py`, `meta_cache.py`, and `meta_refresh.py`. Live desktop use
fetches a bounded set of relevant species in the background; offline/replay/
self-check paths do not request metadata. The per-user, per-format cache has
24-hour freshness, 14-day valid-record retention, six-hour negative entries,
and a 32 MiB cap. The analysis worker pins a provider per battle lifecycle;
new records apply at the next battle. The Data and sharing dialog shows direct
source, per-format coverage/age, pending updates, offline state, and a separate
optional upload destination. Hosted metadata no longer has implicit precedence
or a startup request. Portable staging omits third-party usage/team snapshots.
Automatic upload of newly completed compact recordings is opt-in and starts
only after fresh recipient-bound consent. Older recordings are not backfilled;
the desktop scans while open and on the next launch, with a receipt ledger and
retry cooldown. Export keeps only parsed subtitles paired with protocol lines,
redacts known names and common identifiers, and caps each upload at 8 KiB.
The full archive, transcript, and structural observations stay local; battle details may still
identify a match. See [network/upload contract](HELPER_HOSTED_API.md),
[portable usage](HELPER_PORTABLE.md), and [build policy](HELPER_BUILD.md).
The optional Bug Report tab sends only user-entered text after the user presses
Send; it shares the configured HTTPS server but does not attach recordings or
diagnostics. The sharing consent prompt uses the user's requested short text.
The staging website and disabled battle-log ingestion service are deployed.
The existing portable ZIP passed its checksum and offline analysis/UI checks
after extraction into a path with spaces, with Python and Node absent from PATH.
This is an isolated same-machine check, not clean-machine or live validation.
Clean-machine live/TLS validation, service terms, and
redistribution review remain public-release gates.

Portable preview icon update (2026-09-25): the Bulbagarden downloader accepts
current `Menu Champs` filenames and maps gender, pattern, and regional variants
against the active dex without overwriting base icons. Local PNGs and the
regenerated pHash index cover 378/382 legal M-C species/forms, including
291/293 preview-eligible forms. The four source gaps are Meowstic-F-Mega,
Mimikyu-Busted, Polteageist-Antique, and Sinistcha-Masterpiece; the first two
are battle-only and the last two stay unresolved at preview. The portable
builder now stages the index and preview coordinates and freezes the icon
matcher (OpenCV, Pillow, ImageHash, SciPy, PyWavelets) without EasyOCR or Torch.
The frozen offline self-check loaded 392 indexed icons and matched Goodra-Hisui
and Indeedee-F; the offscreen UI self-check passed. Live preview crop validation
is still pending.

Preview form check (2026-09-25): the source-based live helper now takes one
read-only preview screenshot per match and saves it in the direct-reader
session's `preview_frames/`. The optional sprite matcher promotes only a
confident, unique alternate-form icon when all icons for that public-name pair
exist; later battle evidence overrides it. Synthetic preview-crop and helper
ingress tests pass. The 2026-09-25 three-match journal showed only one
`match_stage=preview` transition but three distinct native preview prompts, so
the prompt starts each capture. No current-session preview screenshot exists for live crop
validation; see the portable preview icon update above for packaging status.
See [Singles helper status](BATTLE_HELPER_SINGLES.md).

UI refresh update (2026-09-24): the companion and compact overlay share health
badges; per-section refreshes and keyed field/Damage/Threat/Sets widgets reduce
churn. Hidden tabs render their latest frame when opened, and compatible
Updating frames keep the previous calculation with its set/Mega scope. Singles
collapses its unused second slot, Speed includes direction/Trick Room captions
and distinct What-if Mega marks, and status accuracy wraps. The offline
HP-label probe now discards 0 widgets with no tab fit; chrome-only transitions fit
none. Focused UI/analysis/Singles/Mega tests: 96 passed. See the
[UI refresh review](BATTLE_HELPER_UI_REFRESH_REVIEW.md) for captures, trace,
and remaining on-screen Windows flash/DPI validation.

Singles helper update (2026-09-23): paired Singles/Doubles captures on Champions
1.2.1 build 3796 establish native BattleRule codes 2/5. Passive direct-reader
packets now choose the pinned Singles or Doubles format automatically, with
build fingerprint and matching-rule checks. Singles uses one native local slot
and one subtitle opponent slot; the private tracker remains Doubles-only.
Both journals replayed, and one Singles board produced damage calculations.
The 2026-09-23 evening lean helper session `20260923_200110_002b03d5`
confirmed a Singles → Doubles transition with continuous journal sequence,
including observed Lucario Mega Z, Charizard Mega Y, and Golisopod Mega.
Mega scenario controls now model base or any eligible form for Speed, Damage,
and Threats; pale What-if Speed marks show unselected hypothetical forms. The lean
`--live` launcher already starts/attaches to a reader, so Connect is disabled
while a live feed is open. Reopening it during an existing session seeds the
follow stream from the journal's reviewed metadata and current sequence; this
was checked against the active evening session without attaching to the game.
Readers started by a helper now carry its PID, stop on window/process exit,
and are replaced if they exit while the helper stays open. Existing readers
that the helper only follows retain their original owner.
See
[singles helper status](BATTLE_HELPER_SINGLES.md).
The Singles API fetch succeeded outside the restricted agent shell: local M-6
cache has 262 species with spreads, no fetch problems, and a 262/262 base-stat
cross-check against the pinned Singles dex.

**Last updated:** 2026-09-26

Runtime separation (2026-09-22): `start_battle_helper_lean.cmd` /
`run_battle_helper_lean.py` start readers with `--helper-only`; original helper
entry points retain the diagnostic profile. Both delegate to the shared
`src/battle_helper/cli.py` and shared analysis/UI/reader code, with separate UI
settings. Mismatched running-reader profiles are rejected without a second
attachment; deliberate journal following can share a feed. Dependencies also
share common constraints. CV package exports are lazy and passive
imports no longer pull in torch/OCR/the tap executor. Optional team/meta flags
now reach Qt and the service. Helper state reads also skip policy tensor/mask
construction (107 sampled packets unchanged across a 9,000-event replay).
Helper/direct tests: 706 passed, one existing Mega-ability expectation failure.
See [performance notes](battle_helper_performance.md)
for offline measurements and validation limits. The
[standalone release plan](BATTLE_HELPER_RELEASE_PLAN.md) records the 2026-09-22
audit of session `20260921_233109_73fdea04`: lean recorder confirmed, exact launcher
unrecorded, journal continuous, termination due to device loss. A fresh offline
9,000-row comparison measured recorder CPU 68.64 s with diagnostics versus 0.53 s
lean with identical journal content. This is not total live CPU telemetry.
Portable private-alpha packaging is now implemented in `packaging/helper.spec`
and `scripts/build_helper_release.py`, with shared source and a versioned runtime
lock. The ZIP is lean-only; existing standard/OCR source launchers are retained.
See [portable usage](HELPER_PORTABLE.md) and [network/upload contract](HELPER_HOSTED_API.md).
The upload server URL is blank by default. Sharing defaults off; new completed
compact recordings upload automatically only after fresh consent, never backfill.
`BATTLE_HELPER_HOME` redirects user data for tests. Reviewed field/MdId tables are
now production resources under `src/cv_bridge/resources`, shared by all profiles.
Validation: 526 helper/reader tests passed; the stale Mega-ability test now checks
the existing Drought resolution. The frozen example calculation and Qt UI work
with Python/Node removed from PATH and a different cwd. Live clean-machine
validation, whole-session performance baselines, and public redistribution review
remain open. Browser work is no longer in scope.

The active effort is the passive direct-memory reader for Pokémon Champions.
Read [DIRECT_READER_HANDOFF.md](DIRECT_READER_HANDOFF.md) for the current evidence,
run commands, safety constraints, and ordered implementation plan. It is the
authoritative continuation document.

## Current status (2026-09-17)

A.3–A.6 remain complete for the agreed logs-only scope. **A.6.1 (live-follow
safety and helper ingress) is implemented offline.** World-root acquisition is owned-pointer-first
(`BattleLocalUserData._battleLocalUserData`), with a **class rediscovery** pass
after battle UI ready. Session `20260916_162655_075e9856` showed those classes
are often missing at attach. Session `20260917_143313_db9c015c` (Champions
1.2.1 / 3796) is the first **positive**: rediscovery then
`owned_local_user` lock, 633 world graphs, Grassy Terrain, zero
`world_graph_unavailable` after lock. Consecutive session
`20260917_145057_7177e17d` (same PID) found those classes at attach, briefly
reused the previous battle root, then locked a new owned user when the hub
vanished. A later JS/Python fix follows a **moved** owned static without
waiting for hub death; leftover graphs while the static still names the last
battle (preview/results) stay accepted. Compact world observations now emit
local `PositionData` occupants. The ingest resolver can map field `a`/`b`
from array indices 1/2 on the roster-intersected local side without
target-select; target-select remains independent cross-check truth. Session
`20260914_110618_89966d2d` replayed 171/171 target overlaps correctly and
cut `stable_battle_slot_mapping_unavailable` 3988 → 3337 of 4404 packets.
Do not treat that as authorization for ordinary live helper use or Milestone B.
One later deliberate live session still has to prove correct-session startup,
live-clock expiration, mid-battle reader-death fallback, direct-shadow dual
operation, helper update/disconnect, and zero taps. A short current-build
recording with an initial pair, one switch, and a target screen should
validate the slot rule live.

A.5 is operational follow + OCR failover: `record_direct_battle` owns Frida;
ShadowLoop tails that journal with `--follow-direct-journal`. Live follow now
uses the consumption clock, rejects `SESSION`/`NEW_SESSION` placeholders, and
failovers if the journal never produces a first row. Integrity/causal poison
clears the private clone and suppresses tensors until a new epoch. `--no-policy`
does not load the live-team manifest or OCR team-contract checks. Journal drain
keeps the most severe terminal reason in a batch. OCR/direct identity conflicts
are fail-closed (no tensors, no helper advice).

A.6 is logs-only: live capture via `record_direct_battle`, no-tap ShadowLoop
policy logging via `scripts/replay_direct_shadow_loop.py` or the live follow
sidecar. The helper can replay a recorder journal with
`python scripts/run_battle_helper.py --direct-journal SESSION` (and
`--ui --follow-direct-journal SESSION` for live tail). Direct helper packets
without `source_time_ns` fail closed. The helper path cannot construct the tap
executor. Taps, `command_ready`, and `state_authority` stay false. Do not run
`python -m src.cv_bridge.shadow_loop --live`.

The A.6 live follow file `shadowloop_direct_follow.jsonl` for session
`20260914_170533_118e0ca6` contains **353** lines (one blocked row and 352
tensor rows), not 354.

1. **Native world/side/team capture** is in the journal. Reviewed Sandstorm /
   Sun / Grassy Terrain / opposing Tailwind / opposing Light Screen apply on
   the private clone. Opponent `PokemonData` stays opaque. Battle Screen
   duration UI stays shelved. Inferred weather still does **not** write the
   clone.
2. **Reviewed MdId names apply** when the packet matches the accumulate-only
   table. Unknown IDs stay unapplied, block affected decisions, and are logged
   in `native_ids.jsonl` plus `unnamed_volatiles.jsonl` (effect fields,
   Pokémon object/HP/status, world context, and decode-worthy subtitles).
   Naming remaining Pokémon volatiles 49/56/66/5/15 is not a gate.
3. **Faint is native.** Same-occupant `IsFainting` / `hp==0` still writes
   active `hp=0`. After a force-switch, native `hp==0` on a previously seen
   player roster member marks **bench memory** fainted (`roster[i].fainted`).
   An idle packet that would leave a living zombie on-field now **vacates**
   that slot (empty, not `fainted` on the slot object) so a later replacement
   can apply. Session `20260914_170533_118e0ca6` player KOs (Milotic /
   Incineroar / Golisopod) no longer end on `stale_active_faint:b`. Switch
   error code 3 is an extra legality negative.
4. **Popup ownership is closed.** Do not recapture it.
5. **A.6 live canary (complete, logs only).** `record_direct_battle` writes
   `a6_canary.jsonl`. `scripts/replay_direct_shadow_loop.py` replays that
   journal through ShadowLoop `direct-primary-no-input` and writes
   `shadowloop_direct_policy.jsonl`. Newest sessions
   `20260914_165150_f1850ab2` (20 policy rows, Light Screen on clone) and
   `20260914_170533_118e0ca6` (33 policy rows, live KOs; empty-slot vacate
   cleared `stale_active_faint:b`) both have `taps_enabled: false`. OCR stays
   diagnostic. Stale-active and missing world graphs skip tensors. Do not
   run `shadow_loop --live`. Milestone B is a separate ask.

Weather id 1 is sun. Ability 99 is No Guard; item 158 is Sitrus Berry.
A.5 is **complete**: ShadowLoop follows a recorder-owned Frida journal
(`--follow-direct-journal`) and latches OCR on reader death without copying
clone state. Missing world graphs do not failover the backend. The previously
validated compact `battle.log` has been replaced by the standardized
`battle.pcb.jsonl.gz` archive plus the derived `battle.txt` transcript. Default
recordings also store native-ID / unnamed-volatile / A.6 canary sidecars instead
of 1 Hz raw graphs. Packet-local faint negatives cover move owners and switch
rows; `command_ready` stays false.

## Current pipeline

The supported product path is Regulation M-C doubles:

1. Showdown logs and simulation produce the structured battle-state inputs used
   to train the BC/PPO policy.
2. The live bridge observes Pokémon Champions, maintains `LiveBattleTracker`,
   builds the same `(39, 25)` tensors and legality masks, and passes them to the
   policy.
3. The existing action executor owns calibrated taps. Direct-reader work is
   passive and must not invoke it.

OCR remains the production perception backend. The direct reader is an isolated,
shadow-only candidate intended to replace unreliable OCR fields after each field
has screenshot-backed ownership, freshness, lifecycle, and legality validation.

## Immediate state

- Direct UI-owned memory reads are feasible, version/hash guarded, and restricted
  to proven player-owned `PokemonData`.
- Own/opponent HP, Team Screen summary labels, move names/PP, controller state, target
  candidates, subtitle text, and popup text have partial reviewed coverage.
- Snapshot-local move ownership works through exact native `PokemonData` joins,
  including the recorded case where team-panel references are null.
- Choice-lock evidence is treated as a temporary negative legality fact;
  `_isInteractable` is not a legal-action mask.
- Guarded native-v2 evidence covers reviewed move, target, Team Screen summary, history,
  and natural-popup cases; history remains non-replaying evidence.
- Ordered history now fails closed as a whole if any native list row/content is
  missing or unavailable. Reviewed turn-5/turn-4 lists retain all 22/13 entries
  with native orders 0..21/0..12 (16/16); event authority remains false.
- Native-v4 session `20260912_020931_e7ffb2dc` cleanly captured inline
  SelectPosition and live Mega processor ownership. Its reviewed shadow contract
  passes 42/42; Mega remains non-authoritative and cannot enable input.
- Native-v3 session `20260912_020352_0392fc0f` is quarantined: it revealed that
  SelectErrorCode is one byte rather than four. Native-v4 corrects the stride.
- Native-v4 session `20260912_143440_6b7253ba` captures 18 stable populated
  switch snapshots. Error codes are indexed by `PokemonData.GroupIndex`, not
  visible plate order. Code 3 matches two fainted brought members and code 2 two
  unbrought members. Frames 406–416 establish code 5 as current active and code 1
  as the legal bench row that visibly offers Switch in. These limited semantics
  are applied only to the reviewed `_changeTiming=2` state.
  The reader now uses GroupIndex as canonical team index and fails closed on an
  incomplete or duplicate join.
- Ordinary Team Screen frames disproved treating every active
  ChangePokemonManager as a switch phase. `_changeOverView=true` is neutral Team
  Screen evidence, not proof of a read-only screen; the corrected broad replay
  makes zero switch-phase claims from those views.
- Active target-button array positions 2/3 map both player-only Pokémon to the
  reviewed left/right tracker slots A/B, with `_myselfIndex` consistency. All 19
  live target snapshots resolve both slots, including the post-switch remap.
  This is snapshot-local; inactive cached canvases are rejected.
- `direct_tracker_shadow` projects timestamped, player-only roster evidence toward
  the existing tracker contract without calling it. Target frames form a complete
  two-player-slot candidate with a snapshot-only blocker; application remains
  unauthorized.
- The unique-snapshot coverage audit over both trusted battle windows reports
  30/30 move-menu owner snapshots, 35/35 target-owner snapshots, 2,184/2,184
  valid player HP/type rows, and 86/86 reviewed direct checks. It also confirms
  no slot persistence outside target screens. The timed switch window, 24/24
  Team Screen fixture and newer 27/27 poison fixture are tracked separately.
- The passive switch audit report `switch_evidence_audit_v5.json` contains one
  stable prepared state observed 18 times. Context-menu timing is now covered
  separately; selected context ownership is covered by the later native-v4
  session below.
- User-recorded session `20260912_214542_dd1b3251` proves Back can remain on a
  Team Screen entered from the Pokémon command. Frames 114/138 are ordinary
  Team Screens; frame 141 visibly offers Switch in for Kingambit. Its clean v2
  replay and reviewed fixture pass 24/24. Self-recording with reported key frames
  is the preferred workflow; live agent engagement is optional.
- User-recorded session `20260912_225903_500f0875` distinguishes context menus
  natively: label code 2 with two active choices is Switch in / Cancel;
  `_changeTiming=2` at forced frame 155 and 0 at voluntary frame 182. Its clean
  replay and review fixture pass 22/22. That recording predates the bounded
  selected-Pokemon reference, so selected choice is intentionally null there.
- User-recorded native-v4 session `20260912_233653_041e134d` closes selected
  switch ownership. Frame 93 visibly highlights Kingambit with Switch in / Cancel,
  while its untruncated native graph resolves `ChangeOverView._pokemon` through
  the unique player plate to Kingambit, canonical team index 3. The reviewed
  shadow contract passes 12/12. The same session contains 16/16 context-menu
  snapshots with native selected ownership, covering voluntary Kingambit and
  forced-replacement Camerupt cases. Command readiness remains unresolved.
- That session also proves `SelectPosition` groups are battle-relative, not
  globally assigned: its opponents use `0x30` and player positions use `0x06`,
  the reverse of the earlier reviewed v4 battle. Side masks now require agreeing
  owned opponent-all and oneself moves in the same snapshot and fail closed on
  missing or conflicting orientation. The new target-orientation review passes
  25/25. For `selected_other_single` and `selected_friend_single`, target-button
  array position plus the oriented mask and a non-null Pokémon reference/non-empty
  label now produces a bounded per-position `selectable_candidate`. Frames 278
  and 458 cover self exclusion and an empty opponent panel retaining stale
  `TargetIndex=0` (37/37). Earlier v4 frame 160 covers Helping Hand selecting only
  Camerupt even though every `TargetIndex` is -1 (19/19). Complete game legality
  and command readiness remain unknown.
- Existing broad frames 76/285/381 validate `ChangeOverView._pokemon` as the
  selected Team Screen summary owner for Kingambit across visible row reordering.
  The field is now in the bounded capture policy.
- User-recorded native-v4 session `20260913_135429_9886782d` closes the first
  positive player-status mapping. `PokemonData.StatusCondition=4` appears for
  Incineroar and Milotic immediately before each owned “was poisoned” subtitle.
  Milotic frames 645/659 confirm the poison icon and `Poisoned` text in the Team
  Screen and Battle Screen. Code 4 now maps narrowly to `psn`; unseen positive
  codes remain unknown. Metadata enum default-value bytes must not be used to
  name those codes (they label 4 as Freeze). The reviewed comparison passes
  27/27. The same recording
  adds a 14/14 before/after Mega Golisopod type/form review (Bug/Water to
  Bug/Steel with `mega_mode` false to true). Its session coverage report maps
  901/901 deduplicated positive-status rows, with the two reviewed fixtures
  passing 41/41 checks in aggregate.
- Popup edge detection suppresses heartbeat/fade duplicates. Screen-reviewed
  collection positions now provide a non-authoritative player/opponent
  `side_candidate` for indices 0/2; activation authority and battle-slot ownership
  remain incomplete. The latest v4 replay has seven correctly sided candidates.
- `command_ready` and `state_authority` remain false. Production OCR/control is
  unchanged.

Focused direct-reader regression result at handoff: **263 passed** (native
faint apply, idle faint vacates the zombie slot, unnamed-volatile context, A.6
canary sidecar, compact policy digest, no-tap ShadowLoop journal replay /
fail-closed policy source, A.5 journal follow + OCR rollback), plus JavaScript and Python syntax
validation. The reviewed
native-v4 replay remains deterministic with 23 non-authoritative shadow
updates. The installed metadata fixture is restored and validated.
The last broader repository run on 2026-09-14 was **1433 passed, 16 failed,
10 skipped**. None of the 16 failures are on `tests/test_direct_*`. They are
OCR CLAMS capture (8), pinned Showdown commit, live-team roster, context
audit, and OCR `LiveBattleTracker` choice-lock log fixtures. Preserve that
classification; do not treat them as A.6 regressions. Details:
`tmp/a6_canary_replay/summary.json`.

## Next work

Milestone A.1.8 is complete. Parser-detected corruption for every replay record
kind, including stale lifecycle records, now routes through unconditional
`poison_integrity()` without causal consumption. Resolver and replay root-cause
provenance retain the first failure within an epoch; replay records later
failure observations separately. Successful finish now requires
`type(exit_code) is int` and value zero, rejecting JSON `false` and `0.0`.
The four regressions pass in the **155-test** direct gate. Two fresh runs of the
reviewed 271-packet native-v4 replay were byte-identical
(`038239587282b153753fe04cc9dfc0fcecde40c485a5da6d593bea9eb61dc247`),
with 23 private shadow applications and truthful `clean_shutdown` health.

Milestone A.2 is complete and passed review with no findings. The private
`LiveBattleTracker` allowlist applies only player active identity, exact HP and
max HP after typed owner, freshness, availability and contradiction checks.
Across the reviewed replay, 23 packets applied 46 values for each approved
field. Three screenshot-annotated target frames pass 21/21 tracker checks and
produce three exact `(39, 25)` tensors and masks. Independent OCR on the same
frames passes only 3/21 checks and differs in 74/60/60 tensor values; those
disagreements remain diagnostic and are never blended into direct state.
Repeated A.2 replay output is byte-identical with SHA-256
`e5a340908bbaa41ef2e2684b7b833bca1c1c53f6e461a5e88d4d710cbf5a2494`.

Milestone A.3 is **complete** for the agreed essential-state scope. An opt-in
`a3-player-active-native-state-v1` policy applies only reviewed player-active
`none`/`par`/`frz`/`brn`/`psn`/`tox`/`slp`, all seven bounded stat stages and
native Mega state to the private tracker after the A.2 identity/HP gate. Unknown status
codes, incomplete stages, stale evidence and owner mismatches are retained as
withheld fields. Current types remain evidence-only because the 25-field
policy tensor has no type field. History, unverified subtitle events and popup
candidates are explicitly tested not to mutate tracker state. The A.2 policy
remains the replay default.

Session `20260913_222929_da6b9ca2` (Ctrl+C / `exit_code=130`, replay terminal
`integrity_lost` from `unsuccessful_finish`) is usable before finish:
`synthetic_integrity_boundaries: 0`. Prefer `stop.request` next time.

A.4 is **complete** as a fail-closed packet-local **negative sketch**. It is
not a positive legal-action mask and does not set `command_ready`. Those
remaining items belong to Milestone B. A.3 logs unnamed Pokémon-level
volatiles (MdIds 49/56/66/5/15) with effect/subtitle/world context instead of
naming them. Native field names for reviewed weather/terrain/Tailwind apply on
the A.3 clone. Same-occupant faint applies from `IsFainting` / `hp==0`.
Player-owned sleep cure is reviewed. Popup ownership is a closed
metadata dead end. Do not recapture the same Battle Screen or repeat
status codes 1–6. Compact journals keep unknown MdIds; live recordings
write `native_ids.jsonl` and `unnamed_volatiles.jsonl` so they can be joined later.

1. Native Battle Screen duration UI is shelved. Session
   `20260914_110618_89966d2d` recorded 203 world graphs with readable
   EffectData. Weather id 4 / MdId 28 / MdId 8 are joined on the A.3 clone.
   Inferred weather apply stays off. Do not recapture the same Battle Screen.
2. Status codes 1–6 are screen-reviewed. Session `20260913_233552_ed40e55d`
   reviews post-cure reset: the same Kingambit object is code 6/`slp` on
   Team 109 and Battle Screen 118 `Asleep`, then code 0/`none` on Team 189
   and Battle Screen 196 after “Kingambit woke up!”. A.3 apply clears
   private-tracker status on that transition. Fainting remains
   `IsFainting` plus `hp==0`.
3. Ability/item MdIds are accumulating in
   `tests/fixtures/direct_reader/champions_mdid_review_v1.json` (`promotion:
   false`). Reviewed names now apply to the private clone, including No Guard
   (99) and Sitrus Berry (158) from Team Screen TMP on
   `20260914_140140_ee586b33`. Unknown IDs stay candidates. HUD A/B
   continuity from the earlier session still stands.

Popup-to-`PokemonData` ownership is closed as a metadata gap:
`SubAnnounceItem` has no `PokemonData` field. Its field named `PokemonIcon` was
proved in session `20260920_201500_e6740439` to be an IL2CPP type-code-18
reference to `UnityEngine.UI.Image`, not the unrelated metadata class
`.PokemonIcon` with number/form/gender/shiny fields. Do not request a popup-owner
or popup-form capture.
Opponent native internals stay opaque. Do not repeat Choice lock, selected
context ownership, or reviewed status codes 1–6.

The false popup inline decoder has been removed; it must never block the valid
popup text lifecycle again. Public native form/gender work is now restricted to
battle-history content (`_pokeNo`, `_form`, `_gender`, `_isShiny`, `_playerSide`).
The September 21 sessions reached persistent `HistoryContainer` and identify
`_historyData` consistently as `System.Collections.Generic.Dictionary`2` (708
observations in `20260921_221858_18196e89`, 3,004 in
`20260921_233109_73fdea04`). The visible `_dataList` remained empty because the
history panel was not opened. The dictionary's count/free-count/version and
entries reference are now allowlisted; compact diagnostics preserve their
values and the entries-array runtime type/opacity. Do not decode entries or
promote numeric form/gender until a live capture establishes the generic value
type and inline Entry stride. Opening Battle History once still provides the
already-reviewed visible-list fallback. History is
joined only by a unique National Dex number match to a text-tracked opponent;
matching sources record corroboration and disagreements become a retained
`identity_conflict` rather than choosing either value.

The same session independently promotes the opponent Indeedee to female from
public move evidence: sequence 5159 records Follow Me after Indeedee withdrew
from slot A and re-entered in B. Replay resolves slot B to canonical `indeedeef`,
clears the ambiguous form candidates, preserves the displayed label `Indeedee`,
and therefore constrains helper stats and meta spreads to the female form. This
does not promote any native numeric gender/form code.

Session `20260921_233109_73fdea04` supplies a second independent Follow Me
positive (sequence 4844), and replay again yields exact `indeedeef`. Session
`20260921_221858_18196e89` is the negative control: Psychic Surge alone leaves
`("indeedee", "indeedeef")` unresolved. These newer battles validate the public
resolver and meta-form handoff, not the native numeric mapping.

Session `20260924_132227_aaccd0c0` exposed the same public-name ambiguity for
opposing Goodra in Singles. The send-out and HUD say only `Goodra`, so the text
reducer carries both `goodra` and `goodrahisui` and leaves typing unknown. At
sequence 4863 our Indeedee used Expanding Force; sequence 4909's resisted hit
resolves the opponent to `goodrahisui` under the pinned type chart. The exact
form survives a switch and the helper labels it `Goodra (Hisui)`. This is
public battle evidence, not a reviewed native form ID; before such evidence,
the form remains unresolved.

The helper also resolves Hisuian Goodra from public Battle Info memory when an
opened panel uniquely matches the opponent: Steel and Dragon type icons or
Shell Armor distinguish it. The resolved form still joins the public `Goodra`
HUD name for HP updates. In the September 24 recording, Battle Info stayed
closed and `HistoryContainer._historyData` held one active dictionary entry
whose value was not decoded; that capture cannot establish a native `_form`
value for Goodra. For automatic identification at send-out, capture Battle
History opened while a visually confirmed regional or sex form is present,
then review the UI-owned `_pokeNo`/`_form`/`_gender` values and mapping. Keep
opponent `PokemonData` opaque.

Milestone A.1.7 absorbing integrity boundary is complete: the typed
ingest contract uses commit-on-success working state, unavailable or fainting
active packets cannot leak slot mappings, same-scene roster changes require
strictly newer corroboration, and simultaneous scene/root changes form one
generation boundary. Global sequence/source-time gates now prevent stale roster
recovery from bypassing quarantine or lowering committed state. Causal
validation precedes metadata, integrity, terminal, scene, roster, and
active-slot mutation, so stale lifecycle packets cannot poison newer state and
sequence-less packets fail closed. A validated metadata mismatch now persists
as resolver poison until reset creates a new validated lifecycle epoch. Each
reset epoch is included in identity keys and emitted raw, typed, field, and
shadow provenance. Lifecycle packets are checked against committed and
quarantined high-water marks. Replay now emits relevant lifecycle and
integrity/error records in journal order and reports `clean_shutdown`,
`incomplete`, or `integrity_lost` terminal health. Pending corroboration
preserves its maximum sequence and source-time high-water marks across sequence
rollback, timestamp rollback, and mixed-order packets. Keep
`tracker_apply_authorized=false`, `state_authority=false`, `command_ready=false`,
and taps disabled. A.5 follow + A.6 logs-only canary on `record_direct_battle`
plus no-tap ShadowLoop journal replay (`scripts/replay_direct_shadow_loop.py`)
or `--follow-direct-journal`;
do not treat that as tap approval. A.4 negatives remain packet-local; do not
mark commands ready.

Terminal ordering is now separate from roster corroboration: lifecycle packets
may supersede pending evidence at equal causal time when their sequence is
newer, while roster promotion remains strictly newer in both dimensions.
Replay terminal health is an ordered state machine requiring the recorder's
successful `finished` contract as the final accepted outcome. Later terminal
records downgrade health, unsuccessful finishes and inferred ordinary-record
integrity loss are persistent failures, and inferred corruption emits a typed
synthetic poison boundary. The reviewed replay remains at exactly 23
non-authoritative applications with truthful `clean_shutdown` health.

Metadata mismatch now follows the same equal-time/newer-sequence safety-event
ordering as terminal and explicit integrity packets. Parser-detected
corruption uses a dedicated poison operation that preserves the offending
record's sequence/time only as provenance and never replays it as causal
evidence. Successful finish requires `ready=true`, and integrity failure is
absorbing: later detach or finish observations cannot replace the preserved
failure reason or restore terminal health.

Automated control is a later, separately authorized milestone. It additionally
requires complete actor/turn readiness, legal move/target/switch/Mega masks and
input acknowledgement. Do not infer any of these from `TargetIndex`, widget
interactability or the four reviewed switch error codes.

Continue offline and search existing recordings first. Selected context-menu
ownership, regular poison code 4, and reviewed status codes 1–6 are closed;
do not request those captures again. Popup ownership cannot be joined:
`SubAnnounceItem` has no `PokemonData` back-reference. Player-owned sleep
cure is reviewed. Metadata enum names must not be used.
The older freeze/thaw window has truncated graphs with zero `PokemonData`
nodes. Do not repeat the Choice lock experiment. Do not send game inputs or
run `shadow_loop --live`. The live A.6 capture is `record_direct_battle`.
ShadowLoop A.5 follow tails that journal (`--follow-direct-journal`) and still
cannot tap. Offline policy logging is journal replay.

Terminology clarification: Battle Info contains both the Team Screen and the
weather/field Battle Screen. The Team Screen is the roster plus optional Pokémon
summary. Back can appear even when it was entered from the Pokémon command, then
be replaced by Switch in / Cancel after a legal row is chosen. Do not infer entry
route, read-only state, or legality from Back or `_changeOverView` alone.

## Parallel work: manual battle helper (offline core landed 2026-09-13)

Native UI implementation handoff: [BATTLE_HELPER_UI_PLAN.md](BATTLE_HELPER_UI_PLAN.md),
with a [visual reference](design/battle_helper_ui_reference.html) based on the
supplied command/Move Info screenshots. **U0–U4 (offline companion) landed
2026-09-14.** **U5 journal wiring landed 2026-09-17** (`--direct-journal` replay
and `--ui --follow-direct-journal` live tail). That is not live-tested on
Champions 1.2.1/3796, not authorization for Milestone B, and not
`state_authority=true`. Missing world or empty `them` stays HP-only; the helper
does not invent opponents.

`src/battle_helper/` now contains a passive analysis core built alongside the
direct-reader migration. It is display-only: nothing in the package imports the
action executor, and no code path sends game input. Read
[BATTLE_HELPER_PLAN.md](BATTLE_HELPER_PLAN.md) section 0 for full status.

- **Engine.** The pinned Showdown Champions simulator runs behind a warm Node
  worker (`tools/champions_engine/engine_worker.js`), chosen over `@smogon/calc`
  because Champions replaces the stat formula and edits move/item/ability data.
- **Champions stats are now exact.** With `Level Clause Mod` absent (Regulation
  M-C), `hp = base + points + 75` and `other = base + points + 20` with a
  truncated nature multiplier; `evs = 8 * points - 4` reproduces the cartridge
  level-50 formula exactly. Verified against the simulator over 5,511 rows with
  zero mismatches.
- **Differential validation.** 24 damage ladders plus stats, effective Speeds and
  action priorities across four reviewed boards match the simulator exactly.
  Latency is 24 ms mean / 41 ms max per board against a 250 ms budget.
- **In-game spread frequencies.** Opposing sets are weighted by real in-game usage
  from the Pokémon Champions Battle Data API (`championsbattledata.com`), cached by
  `scripts/fetch_champions_battle_data.py`. This is the only source that supplies
  spread distributions: Pikalytics publishes none for Champions, and Smogon's chaos
  dumps cover the Showdown ladder and only Regulation M-B. 84 species cached; the
  published ten spreads per species cover a mean of 46% of the population, and that
  coverage is reported with every KO probability.
- **Second stat-formula confirmation.** The API displays every species at zero
  investment, which under the Champions formula is `base + 75` (HP) / `base + 20`;
  all 79 species with published base stats agree, zero mismatches. This is the first
  check against the *game* rather than the simulator, but covers only the
  zero-investment baseline.
- **Offline native UI (U0–U4).** PySide6 companion in `src/battle_helper/ui/`.
  Default 480×860 panel beside the emulator; optional compact overlay
  (400×400 so the speed line can stack). Worker
  thread owns the Node engine. Late results are rejected by source generation
  plus UI request revision. **2026-09-18:** the speed matrix is replaced by a
  shared numeric Effective Speed line (Pokémon icons, team outlines, collision
  lanes, exact values or ranges). Hover/focus/click reference cards show ability
  name/effect/provenance and form-specific base stats. Ability text is enriched
  from the pinned Showdown text tables in `dump_champions_dex.js`. Compact
  overlay stays click-through; cards there require Arrange/layout mode.
- **Direct journal helper (U5 ingress).** `direct_ingress.py` replays or tails
  recorder journals into `helper_packet` envelopes. Live follow uses the
  consumption clock; replay uses captured `source_time_ns`. World-pending and
  empty-opponent boards keep HP/identity and suppress damage/speed/threats.
  When player `a`/`b` are unresolved, the HUD still shows unslotted player HP
  (unique live-team max HP or types; HUD objects if present) without assigning
  slots.   When world `PositionData` array indices 1/2 uniquely identify the local
  pair, the helper shows those as player A/B without waiting for clone apply.
  Opponent A/B are imputed from native subtitle text (`Trainer sent out X and Y`
  is A then B; a withdraw/faint plus one send-out fills that slot; Mega stays
  put). Enemy HUD HP% and Battle Info icons join by unique public name. HUD
  collection index is never A/B. Opponent `PokemonData` is not read. Advice stays
  blocked until both sides have slotted actives. Own-team spreads load from
  `teams/champions_live_team.txt`. No Frida attach,
  no taps, `state_authority` stays false. A short live check (leads + switch +
  target screen on 1.2.1/3796, with Battle Info opened once) is still wanted.
- **Tests.** `python -m pytest tests/test_battle_helper_*.py tests/test_direct_policy_source.py tests/test_battle_helper_direct_ingress.py -q`
  Engine-backed tests skip cleanly without Node or the pinned checkout. Widget
  tests skip if PySide6 is missing.
- **Commands.** `python scripts/run_battle_helper.py --spec <file>`,
  `--replay <file> --all`,
  `python scripts/run_battle_helper.py --direct-journal logs/direct_reader/SESSION --json`,
  `pip install -r requirements-ui.txt` then
  `python scripts/run_battle_helper.py --ui --spec tests/fixtures/battle_helper/board_recorded_snow_ninetales.json`,
  `python scripts/run_battle_helper.py --ui --direct-journal logs/direct_reader/SESSION`,
  `python scripts/run_battle_helper.py --ui --follow-direct-journal logs/direct_reader/SESSION`,
  `python scripts/refresh_battle_helper_data.py --all`,
  `python scripts/fetch_champions_battle_data.py --limit 80`,
  `python scripts/battle_helper_engine_spike.py --report`.

Biggest remaining helper gaps: nature rounding on an invested stat screen;
damage-based inference and scenarios (the M4 joint-bundle Speed posterior is
implemented); a live 1.2.1/3796 helper session (initial pair,
one switch, one target screen) to confirm slot mapping and follow disconnect.
Opponent species/HP/sets are not read from opponent memory. Native send-out
and switch lines impute opponent A/B; enemy HUD percents and Battle Info icons
join by unique public name. Invested HP matches a recorded HUD
(Milotic 202, Incineroar 200 on `20260913_230154_ac4b01d4`), and that same board
is the first real damage event in the fixture set (Throat Chop vs Alolan
Ninetales). Warm analysis on that spec is about **203 ms** total (context 26 ms,
outgoing 101 ms, incoming 73 ms) — under the 250 ms budget, so do not promise
sub-250 ms *paint* as a separate claim. Season `M6` is Regulation M-C
(Rillaboom and Baxcalibur are in the snapshot). Mega stones used at least 10%
are calculated as the Mega forme. Native screenshots:
[docs/design/screenshots/](design/screenshots/). Overlay click-through and
125/150% DPI still need a manual Windows session with the game.

`DirectStreamSnapshotAdapter` consumes `helper_packet` envelopes from
`direct_ingress` (journal replay or live tail). It fails closed on stale,
regressed or integrity-lost packets, keeps HP when world data is pending or
player slots are unresolved, and does not invent opponents from preview or OCR.
A live 1.2.1/3796 helper session is still the remaining validation; do not treat
journal wiring as Milestone B.

## 2026-09-24 live follow-up

- Recording `20260924_143207_6c2a99cd` includes the local male Indeedee from
  `teams/singles_bss_team.txt`. The visible Battle History row reports Pokédex
  876, form 0, gender 0 while Battle Info names Indeedee and shows Psychic
  Surge/Focus Sash. This validates that exact male tuple in the public UI graph.
  It does **not** establish the native indices for female Indeedee or other
  regional, size, color, or gender forms. Keep unsupported tuples as candidates
  until a matching live alternate is captured; do not infer each family's form
  order from the Pokédex or Showdown order. Battle Info's current raw `typeIds`
  in this recording are pointer-like values, not validated type enum values;
  the observation normalizer rejects them.
- The same recording exposes Psychic Terrain as reviewed world effect MdId 30,
  ExKind 227, with lifespan 5 and elapsed turns 0–4. Replay now reports 5, 4,
  3, 2, 1 remaining turns. Static terrain labels and descriptions no longer
  restart the text-derived clock.
- The companion now holds the largest expanded content height for a battle and
  releases it at battle end. `--live` opens the UI before reader discovery;
  retry waits for LDPlayer when ADB has no usable device. A per-user Qt lock
  prevents a second UI process from launching another reader.
- Unqualified opponent names now gain stable, legal alternate-form candidates
  from the active format dex (26 families in the current doubles snapshot),
  excluding Mega and other battle-only forms. A complete distinctive pair of
  public type icons can resolve a unique candidate once icon extraction is
  validated; a single type icon cannot.
  Unknown native form numbers do not select one of those candidates. The
  companion labels an unresolved form without prompting the player to open
  Battle Info or Battle History; preview OCR and other validated evidence can
  resolve it when available.
- **2026-09-24 reconnect follow-up:** Live UI startup now retries roughly every
  five seconds without a modal error while LDPlayer/observer access is
  unavailable. An owned-reader reconnect failure also returns to this quiet
  retry state. A new reader source generation clears the previous battle's
  held companion height and forces one complete widget refresh, avoiding a
  leftover expanded layout on the waiting screen.

## Repository rules

- Use conda environment `PokemonChampBot` (Python 3.11).
- Change ranked regulation only in `config/regulation.py` (`CURRENT_REGULATION`).
  Format IDs, team/meta paths, and live/corpus gates derive from that switch.
- Preserve `.env`, `logs/direct_reader/`, checkpoints, datasets, and uncommitted
  user changes unless a task explicitly targets them.
- Do not revive removed Regulation M-A, gauntlet, archive, or chronological
  experiment notes. Regulation M-B remains a legal subset of M-C; do not treat
  it as the current ranked format.
- Prefer [architecture_map.md](architecture_map.md) and this handoff over old
  paths or historical run logs.
