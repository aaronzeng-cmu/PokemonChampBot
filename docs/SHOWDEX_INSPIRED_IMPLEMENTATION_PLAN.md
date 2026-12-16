# Showdex-inspired helper improvements — implementation handoff

Prepared: 2026-10-10. Status: Phases 0–2 complete; awaiting the user's checkpoint before Phase 3. Validation evidence is recorded below.

## Task for the implementing agent

Implement the phases below in order, validating each before continuing. Begin by reading `AGENTS.md`, `docs/AGENT_HANDOFF.md`, `README.md`, and `docs/architecture_map.md`, then inspect the current source: this working tree already contains substantial uncommitted work. Preserve it. This plan is based on the source present on October 10, not merely committed HEAD.

Deliver the shared source features and focused regression coverage. Update this document with completion evidence, actual test commands/results, and remaining limitations. Do not prepare a portable ZIP, deploy anything, attach to the emulator, change log-sharing behavior, or operate the game as part of this task. Existing clean-build work remains paused. Offline replay and UI validation are in scope.

Use `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe` for Python. All format IDs and regulation-dependent paths must derive from `config/regulation.py`; do not introduce hardcoded regulation identifiers. Both helper launch profiles must continue to use the same implementation.

## Intended result and sequence

1. Explain and locally record the exact calculation accepted for presentation.
2. Expose normal/critical damage and individual damage rolls.
3. Expand existing Mega/switch previews into reversible hypothetical editing.
4. Save and reopen a calculation position, including its assumptions.
5. Add a development-only differential harness using Showdex's Champions calculator.

Phases 1 and 2 form the first useful milestone and should be independently reviewable. Phase 3 builds on their shared context model; phase 4 builds on phase 3. Phase 5 is independent of the UI features and must not become a runtime dependency or delay an otherwise validated UI milestone.

Deferred: damage-based opponent-spread inference, recoil/recovery modeling, full-turn simulation, automatic move recommendations, arbitrary move editing, and broad UI redesign. These were possible follow-ups in the review, not requirements for this implementation.

## Existing foundations to reuse

- `src/battle_helper/contracts.py`: provenance-bearing facts, snapshots, joint candidate bundles, and `Scenario` / `ScenarioChange` / `Correction`. Their presence does not mean a general scenario editor is already wired.
- `src/battle_helper/results.py`: `CandidateDamage` already carries normal and critical distributions; `MoveDamageResult` carries per-candidate results and scope.
- `src/battle_helper/damage.py`: calculation adapter, candidate aggregation, per-candidate HP inversion, critical distribution parsing.
- `src/battle_helper/engine/context.py`: observed facts take precedence over candidate fillers; context construction records assumptions.
- `src/battle_helper/service.py`: candidate matching, Speed inference, bounded damage analysis, incoming threats, and orchestration.
- `src/battle_helper/ui/requests.py`: calculation identity, one in-flight/one pending request, source-generation and revision rejection.
- `src/battle_helper/ui/worker.py`: owns the service/Node engine, applies Mega choices, and builds the presentation. Metadata is pinned per battle lifecycle.
- `src/battle_helper/ui/controller.py`: selections, switch preview, request submission, accepted results, frozen state, and retained Updating frames.
- `src/battle_helper/ui/presentation.py`: shared Qt-free presentation, cell detail/copy text, explicit uncertainty and coverage captions.
- `src/battle_helper/ui/main_window.py` and `overlay.py`: shared presentation consumers. Details and a Copy button already exist.
- `src/battle_helper/mega_scenarios.py` and `switch_preview.py`: existing hypothetical transformations, including their lifecycle restrictions.
- `src/battle_helper/spec.py` and `observation_adapter.py`: offline specs and snapshot sources. Reuse their validation; do not assume the current spec format is a lossless serializer for all runtime facts.
- `config/helper_paths.py`: portable user paths; `BATTLE_HELPER_HOME` isolates test output.
- `src/battle_helper/localization.py`, `ui/localization.py`, and catalogs under `resources/`: ten-language UI and name support.

## Invariants across all phases

- The helper remains passive. Never construct an action executor or grant input authority.
- Keep observed snapshots, team files, observation journals, and hypothetical calculations separate. Editing a scenario must not change observed provenance or train the inference system with invented evidence.
- Preserve coherent joint candidate bundles, per-candidate HP intervals, unknown/unlisted alternatives, and probability scope. Candidate ranking is not a probability.
- Keep existing source-health, identity, world-pending, missing-opponent, and stale-data gates. A hypothetical edit must not turn a blocked live board into apparently valid live advice.
- Every result must remain associated with its exact calculation inputs, selected candidate, source generation, scenario revision, and engine/data versions.
- An Updating frame must retain its old calculation context and explanation together; never describe old damage using new HP, conditions, or assumptions.
- Preserve Singles/Doubles behavior, both launch profiles, compact overlay click-through, localization, and the existing freeze/reconnect semantics.

## Phase 0 — establish a baseline

Inspect repository status and the relevant tests before editing. Run a bounded baseline of request, presentation, analysis, Mega, switch-preview, and engine tests. Record unrelated failures separately rather than repairing unrelated code.

Confirm the local engine and dex are available and engine-backed tests actually execute. Read `docs/battle_helper_performance.md` before making performance claims. The existing approximate 250 ms analysis budget is not a guaranteed screen-paint latency.

Use the recorded snow-board fixture plus synthetic Singles and Doubles variants. Existing October investigation recordings may be used locally if available, but do not require private recordings for committed regression tests or commit their contents.

## Phase 1 — calculation explanations and local receipts

### Data and implementation

Introduce a typed, immutable calculation-context/result record (suggested new module: `src/battle_helper/calculation_receipts.py`). Build the calculation data in the worker/service from the actual resolved contexts and final selected candidate. Do not reconstruct it later from mutable controller state or by parsing display strings.

Separate three identities: observed input snapshot, effective calculation inputs after candidate/scenario resolution, and delivery of the result to the UI. A receipt should include:

- Schema version; session/battle/lifecycle identity; original source sequence and fingerprint; source generation/request revision; calculation fingerprint and scenario revision.
- UTC creation/delivery timestamps and source-relative timing where needed. Persisted monotonic clock values are diagnostic only, not valid freshness clocks after restart.
- Format, engine and dex versions, actual metadata/provider revision or content hash, candidate definitions and weight basis. `team_index.version` alone is not sufficient to identify every upstream spread provider.
- Effective own sets and all analyzed joint bundles necessary to reproduce displayed selected results, envelopes, and coverage. Store actual values, not only mutable cache IDs.
- Attacker/defender identity and form, HP observation and candidate-derived HP interval, stat system/points/nature, resolved stats and boosts, item/ability and provenance, current types, relevant volatiles, field/side effects, and scenario overrides.
- Query details and returned results: move, effective power/type where reported, target/spread scope, Helping Hand, normal/critical distributions, conditional KO scope, assumptions, and unsupported cases.

Reuse resolved engine payloads/reports where practical. Distinguish a configured condition from a modifier demonstrably applied by the engine. If the engine cannot provide a modifier explanation, say so or extend its structured response; do not fabricate a mathematical modifier trace. Reject or explicitly mark unsupported mechanics.

### UI

Extend the existing damage/threat detail view with a compact **Calculation inputs** section and a **Why this number?** explanation. Show selected spread, relevant boosts, item/ability, field conditions, power/type, and target scope, with Observed / Team / Candidate / What-if provenance. Keep unknown values visibly unknown.

Extend Copy to include these inputs, output scope, and a receipt identifier. A structured local export can carry the full record. Do not put raw internals into the main damage grid; progressive detail should preserve the compact layout.

### Recording semantics

- Record only new calculation presentations accepted through the request gate and delivered by the controller. Rejected worker results and results completed while frozen are not new displayed calculations.
- Call the event `presentation_delivered` (or equivalently precise wording). Controller delivery does not prove that Qt painted a frame; do not label it a rendered-frame capture.
- Tie retained Updating/frozen presentations to the original receipt. Header-only changes must not manufacture a new calculation receipt.
- Deduplicate by calculation content/assumptions/results, not just damage text: different assumptions can produce identical damage. Preserve a later A → B → A transition; suppress consecutive duplicates.
- Default to bounded local recording for new live sessions, with a desktop preference to disable it. Keep replay/self-check disk recording off by default; explicit Copy/export remains available.
- Use `user_root()` and a separate receipts directory. Suggested initial policy: total 10 MiB, maximum age seven days, and a bounded background write queue. Enforce byte limits, rotate safely, and expose write/drop/disabled status without interrupting analysis. Do not block the GUI or silently present a partial receipt as reproducible.
- Include no raw journal, screenshot, trainer nickname, username, absolute local path, or unrelated diagnostic dump in a receipt. These records remain outside every automatic upload/export scanner; existing sharing contracts do not change.

### Acceptance

An exported receipt reconstructs the selected result and displayed envelope from pinned inputs without current metadata. The user can inspect assumptions for both outgoing damage and incoming threats. Tests cover late/rejected results, source changes, frozen results, retained Updating frames, same-damage/different-set changes, write failures, queue limits, retention, and exclusion from automatic uploads. Logging errors never stop live updates.

## Phase 2 — critical-hit and roll inspection

Add Normal / Critical comparison inside the detail view. Keep the primary damage grid in its existing normal-hit mode for this milestone so a detail toggle cannot silently change other panels.

Use `CandidateDamage.distribution` and `crit_distribution`; `damage.py` already parses `crit_rolls` returned by `tools/champions_engine/engine_worker.js`. Do not approximate critical damage by multiplying normal damage.

Display individual rolls (group duplicate values with multiplicity if useful), HP and percentage range, and the number/fraction of rolls that KO. For uncertain opponent HP, show the existing best/worst HP bounds rather than selecting a convenient exact value. Preserve single-candidate versus cross-candidate probability scope. Label all KO fractions as conditional on connecting and, for the critical panel, conditional on a critical hit; they are not critical-hit probabilities.

Unavailable critical distributions, immunity, status moves, and unsupported/multi-hit cases must display their existing explicit status. Do not coerce them to a standard 16-roll ladder.

Acceptance tests: engine-backed normal/critical differences; a case where critical mechanics bypass applicable stages/screens; rounded opponent HP; duplicate rolls; immunity/status/unavailable data; outgoing and incoming views; copy text matches the selected detail mode; toggling details leaves observed state, grid values, and engine request count unchanged.

## Phase 3 — general hypothetical editor

### Model and calculation path

Add a pure scenario transformation module (suggested `src/battle_helper/scenarios.py`) and a compact editor integrated with the existing controls. Extend the current scenario contracts instead of adding an unrelated shadow-state model. Distinguish factual corrections from hypothetical edits; this phase implements hypothetical edits only.

Carry an immutable, revisioned scenario through `AnalysisRequest`, the worker, `AnalysisSnapshot`, and `HelperPresentation`. Maintain separate observed and calculation fingerprints. Include scenario identity in refresh compatibility, retained-analysis copying, receipt generation, and late-result rejection.

Document one transformation order, used by Speed, outgoing damage, incoming threats, and explanations:

1. Start from the observed board and existing validated switch-preview placement.
2. Resolve candidate sets and existing Mega choices.
3. Apply explicit hypothetical field/entity/set edits to a separate calculation board and joint bundle.
4. Build the engine context and calculate once through the shared service.

Manual candidate item/ability values alone cannot override already observed values because `ContextBuilder` deliberately gives observations precedence. Solve this with the explicit hypothetical calculation layer, preserving the untouched original facts and labeling the override. Do not weaken normal observation precedence globally.

Support initially: selected opponent spread/nature, item/ability, HP, attack/defense/special/speed stages, weather/terrain, screens, Tailwind/Trick Room, and Helping Hand for the relevant query. Reuse current stat/dex/field validation. Do not auto-fill an unknown spread with zero points or reinterpret Champions points as classic EVs.

Keep a custom joint bundle coherent: copy the selected assignment, modify the requested member, retain partners, give it a distinct scenario ID, and remove any claim that the custom assignment has the original usage probability. Avoid presenting a custom scenario as population coverage. Existing candidate envelopes may be retained only with an explicit separate scope.

Historical move-order evidence must not constrain a counterfactual Speed state as if it had actually occurred. Identify which edits invalidate those constraints and omit them from the scenario analysis with an explanation; keep the original evidence on the observed board. Apply analogous rules to any future damage inference.

### Lifecycle and UX

- Show a persistent What-if badge, edited-field markers, reset per field, and **Return to observed field** for all edits including existing Mega/switch previews.
- Bound entity edits to session/battle/lifecycle/entity identity, not A/B labels. Clear on source/battle changes and end. Active-only HP/stage edits clear on switch-out, faint, or replacement; identity-bound set assumptions may survive a switch within the same battle if the entity remains resolved.
- In live-follow mode, retire a field override when a newer accepted observation changes/reveals that same field; show a brief explanation. Unrelated HP ticks must not erase an item assumption. Deliberately exploring a contradiction against an already known value remains allowed as a clearly marked scenario until new evidence changes it or reset is requested.
- Field overrides expire on relevant observed field transitions. Reject invalid entity/form/format combinations explicitly. If form changes invalidate a spread/item/ability edit, clear the invalid edit with a reason.
- Preserve existing frozen-control behavior. Detached saved scenarios in phase 4 provide durable editing without live invalidation.
- Preserve the existing forced-switch eligibility rules. This phase does not add arbitrary voluntary switching, entry hazards, entry abilities, or a full switch simulator.

Acceptance tests must prove observed snapshots and original bundles are unchanged, same-sequence edits recalculate, reset restores the original result, all three analysis views share one scenario, pending results cannot overwrite newer edits, and existing Mega/switch combinations remain consistent. Exercise lifecycle invalidation, inferred Speed contradictions, explicit absent item versus unknown item, custom-weight handling, and invalid Champions point totals.

## Phase 4 — save and reopen an analysis position

Provide **Save analysis position…** and **Open analysis position…**. Use a versioned bounded JSON document with optional title/note; suggested module `src/battle_helper/saved_positions.py`. Save atomically under the user data root by default, with explicit Save As available.

Reuse phase 1 serialization for the observed board, effective inputs, own sets, analyzed candidate definitions, selected bundle, scenario, and engine/dex/provider identities. Include necessary roster/coverage context and a reference receipt ID. Do not serialize Qt objects or require the original journal or current caches to reopen it. Audit any fields lost by the existing spec loader before choosing to extend that format versus using a wrapper.

Open as a detached offline analysis source with no network/reader connection and a prominent Saved position label. Keep saved evidence time for reference but use proper offline-source freshness semantics. Loading a file must not revive a live session or turn formerly blocked/incomplete evidence into verified input. Deliberately supplied manual offline inputs retain manual provenance.

Validate file size, schema, all enums and numeric ranges, identifiers, assignments, and format. Reject unknown future schemas. A mismatched engine/dex version produces a visible compatibility notice: retain historical outputs as historical, and label any new computation as a recalculation with the installed versions. Do not silently reinterpret an old regulation as the current one or fetch/install dependencies on open.

Acceptance: save/open round-trip preserves normal/critical rolls and chosen assumptions under matching versions, works offline after caches change, and supports two independent edits of the same saved position. Test malformed/oversized documents, missing dependencies, older/different format versions, atomic write failure, and incomplete snapshots.

## Phase 5 — development-only calculator comparison

Reviewed Showdex source: v1.4.2, commit `165abdb05ad08c5b286f71e21cc1907852efd76f`. The review checkout is under ignored `tmp/research/showdex` if still available. Treat it as reference source; do not execute its installation scripts blindly or make it a shipped dependency.

Their calculator is a patched `@smogon/calc@0.11.0`, not the stock package. Pin the actual Champions-capable implementation and its patch/content hashes in a separate development harness. Inspect its API, dex mapping, and version compatibility first. Prefer a process/JSON adapter over copying Showdex UI code; any redistribution needs the applicable upstream license notices and obligations handled before inclusion.

Suggested harness: `scripts/compare_helper_calculators.py` plus a development-only Node adapter under `tools/`. Input fixtures must be fully specified and tagged with stat system, level, format, and dex version. Normalize the inputs, never normalize away genuine numerical differences.

Compare resolved stats, effective move power/type where available, complete sorted damage distributions with multiplicities, immunity behavior, and normal/critical results. Only compare mechanics supported by both engines. Unknown data, unsupported mechanics, and version incompatibility are explicit skipped/unsupported cases, not passes.

Initial fixture matrix: neutral baseline; invested stats and nature rounding; relevant base/Mega forms; weather and terrain; screens and critical hits; burns and stages; singles versus doubles spread targeting; representative ability/item interactions; resist berry and immunity. Use active-regulation dex validation and small synthetic fixtures. Add appropriate non-level-50 cases only where both sides support them; do not expand production format scope to satisfy the harness.

Produce a machine-readable mismatch report with reproducible inputs and both dependency versions. Verify the harness with a deliberately mismatching test double. Investigate mismatches before modifying our engine: Showdex is a second implementation with shared Showdown ancestry, not an independent in-game oracle. Keep dependencies outside portable runtime locks and release bundles. This harness should be explicitly invokable without requiring it for ordinary helper startup/tests.

## Verification and delivery

Run focused tests per phase and then the combined affected helper regression group. Existing files include:

- `tests/test_battle_helper_ui_requests.py`, `test_battle_helper_ui_analysis.py`, `test_battle_helper_ui_presentation.py`, `test_battle_helper_ui_widgets.py`.
- `tests/test_battle_helper_damage.py`, `test_battle_helper_engine.py`, `test_battle_helper_service.py`, `test_battle_helper_speed.py`.
- `tests/test_battle_helper_mega_scenarios.py`, `test_battle_helper_switch_preview.py`, and relevant localization/portable/upload tests discovered in the current tree.

Add dedicated receipt, scenario, saved-position, and comparator tests for behavioral gaps; avoid tests that merely duplicate implementation. Use temporary `BATTLE_HELPER_HOME` paths for all disk-writing tests. A focused command pattern is:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest `
  tests/test_battle_helper_ui_requests.py `
  tests/test_battle_helper_ui_analysis.py `
  tests/test_battle_helper_ui_presentation.py `
  tests/test_battle_helper_damage.py `
  tests/test_battle_helper_engine.py `
  tests/test_battle_helper_mega_scenarios.py `
  tests/test_battle_helper_switch_preview.py `
  -q -p no:cacheprovider --basetemp tmp/showdex-plan-pytest
```

Expand that list to new tests and affected UI/localization suites as implementation proceeds. Report skips explicitly, particularly engine/PySide6 skips; a skipped engine test is not numerical validation. If Node worker files change, run `node --check` on each changed JavaScript file.

Use the existing offline capture scripts to inspect companion and overlay layouts in Singles/Doubles, normal/critical details, long localized labels, and hypothetical scenarios. Add all new user-facing strings through the localization system, with catalog/placeholder coverage. Verify keyboard operation and unchanged click-through behavior. Distinguish automated/offscreen checks from manual Windows/DPI or live checks that remain pending.

Measure a repeatable warm replay before/after phases 1–3. Confirm bounded disk/queue growth, no GUI-thread file I/O, and no new engine work when opening details or toggling Normal/Critical. Report measured analysis timing without claiming a paint-time improvement.

Finish by updating this plan and `docs/AGENT_HANDOFF.md` with implemented behavior, validation evidence, and outstanding limitations. Provide a concise file summary and reviewable phase boundaries. Do not claim a release or live validation, and do not commit private recordings, `.env`, team backups, or downloaded upstream trees.

## Upstream implementation references

- [Calculation descriptions and change-only successful-calculation logging](https://github.com/doshidak/showdex/blob/165abdb05ad08c5b286f71e21cc1907852efd76f/src/utils/calc/calcSmogonMatchup.ts).
- [Observed values versus editable overrides](https://github.com/doshidak/showdex/blob/165abdb05ad08c5b286f71e21cc1907852efd76f/src/redux/actions/syncPokemon.ts).
- [Damage details, rolls, recoil/recovery descriptions](https://github.com/doshidak/showdex/blob/165abdb05ad08c5b286f71e21cc1907852efd76f/src/utils/calc/parseMatchupDescription.ts).
- [Critical-hit controls](https://github.com/doshidak/showdex/blob/165abdb05ad08c5b286f71e21cc1907852efd76f/src/components/calc/PokeMoves/PokeMoves.tsx).
- [Battle duplication into standalone analysis](https://github.com/doshidak/showdex/blob/165abdb05ad08c5b286f71e21cc1907852efd76f/src/pages/Calcdex/Calcdex.tsx).
- [Champions stat formulas](https://github.com/doshidak/showdex/blob/165abdb05ad08c5b286f71e21cc1907852efd76f/src/utils/calc/calcPokemonStat.ts) and [patched calculator dependency](https://github.com/doshidak/showdex/blob/165abdb05ad08c5b286f71e21cc1907852efd76f/package.json).

## Completion record

- Phase 0 baseline: complete (2026-10-10); user approved proceeding to Phase 1.
- Phase 1 explanations/receipts: complete (2026-10-10); user approved proceeding to Phase 2.
- Phase 2 critical/roll details: complete (2026-10-10); validation evidence below. Awaiting the user's requested checkpoint before Phase 3.
- Phase 3 hypothetical editor: pending.
- Phase 4 saved positions: pending.
- Phase 5 differential harness: pending.
- Phase 1 regression, offline visual QA, and baseline comparison: complete; repeat appropriate validation as later phases change the implementation.
- Phase 2 regression, offline visual QA, and warm comparison: complete.
- Combined validation across all phases: pending.
- Portable build and live emulator validation: outside this task.

### Phase 0 evidence — 2026-10-10

Read repository instructions, the handoff, README, architecture map, performance
notes, and the relevant tests before editing. The working tree already contains
substantial modified and untracked source, tests, teams, and documentation;
preserved existing changes. This phase changes only this plan and the agent
handoff, with disposable validation artifacts under ignored `tmp/`.

Baseline command, run from the repository root with the dedicated interpreter:

```powershell
$env:BATTLE_HELPER_HOME = Join-Path (Get-Location) 'tmp/showdex-phase0-home'
$env:QT_QPA_PLATFORM = 'offscreen'
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest `
  tests/test_battle_helper_ui_requests.py `
  tests/test_battle_helper_ui_analysis.py `
  tests/test_battle_helper_ui_presentation.py `
  tests/test_battle_helper_ui_widgets.py `
  tests/test_battle_helper_damage.py `
  tests/test_battle_helper_engine.py `
  tests/test_battle_helper_service.py `
  tests/test_battle_helper_speed.py `
  tests/test_battle_helper_mega_scenarios.py `
  tests/test_battle_helper_switch_preview.py `
  tests/test_battle_helper_singles.py `
  tests/test_battle_helper_runtime_profiles.py `
  -q -ra -p no:cacheprovider --basetemp tmp/showdex-phase0-pytest `
  --junitxml tmp/showdex-phase0-results.xml
```

Result: **200 passed in 13.14 s; zero failures, zero skips**. This includes 21
engine tests, 44 Qt widget tests, the recorded snow presentation, synthetic
Singles/Doubles switch previews, Singles engine routing, and shared-launcher
profile checks. No unrelated test failure was found in this bounded group;
this is not a claim about the entire repository suite. The initial sandboxed
collection stalled in `poke_env.concurrency` while Python's asyncio loop tried
to create a local socket pair. Those attempts were stopped; rerunning outside
the sandbox succeeded without source changes or mocking the engine.

Runtime confirmed: Python **3.11.15**, Node **v24.13.1**, local
`pokemon-showdown-sim` engine protocol **1**, and both format dex bundles.
(Superseded on 2026-12-05: the M-D bundles come from the pinned engine `fa76963`, doubles
content SHA-256 `3c3f0d82b44f…`, singles `19d51847ea49…`.) M-C dex provenance was commit `aa6d5f0856d24679be8f5df167d1b528c2dcbd71`;
Doubles dex content SHA-256
`9b627837bd08e77a94b95dbd4b28291675d939beb623dd1c01f4229fa98bba9f`,
Singles dex content SHA-256
`1f8d36d77e61a647d7d830168739ed4387aefb946a4888d6b6a989e14a59762b`.
Engine-backed checks actually executed, including stats, complete damage
ladders, spread targeting, Mega forms, immunities, and worker restart behavior.

Warm offline baseline: the local recipe `tmp/showdex_phase0_warm.py` calls the
real shared `AnalysisWorker._analyze` on the recorded snow spec and synthetic
Singles/Doubles boards, using format IDs derived from `REGULATION`. Each case
uses one warm worker, two discarded warmups, and five measured requests with
the same inputs. Outgoing/incoming results and selected bundle hashes were
stable across all five measured requests. With the environment variables above:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' tmp/showdex_phase0_warm.py
```

- Recorded snow: median service analysis **167.63 ms**, complete worker call
  **170.72 ms**; four analyzed bundles, selected `ingame_0`.
- Synthetic Singles: median service analysis **8.41 ms**, complete worker call
  **9.15 ms**; one observed-only bundle. This smaller workload is not comparable
  to the four-bundle Doubles cases as a format performance claim.
- Synthetic Doubles: median service analysis **165.89 ms**, complete worker call
  **169.09 ms**; four analyzed bundles, selected `ingame_0`.

`tmp/showdex-phase0-warm.json` retains exact specs, engine/dex identities,
fingerprints, bundle IDs, result hashes, and all timing samples for the later
comparison. These local artifacts are ignored, not release inputs. Metadata was
loaded locally; no private recordings were required. Later phases must hold the
inputs and metadata constant when comparing these timings. This is a repeated
offline board replay, not a journal-ingestion or Qt paint measurement.

Limitations: no manual Windows/DPI or click-through validation, no live emulator
attach, no portable build, and no Phase 1–5 implementation yet. Combined
post-change regression, visual QA, receipt disk/queue bounds, and before/after
performance comparison remain pending. User checkpoint required before Phase 1,
as requested in this chat.

### Phase 1 evidence — 2026-10-10

Implemented immutable `CalculationInputs`, `ContextCalculation`,
`QueryCalculation`, and `CalculationReceipt` in
`src/battle_helper/calculation_receipts.py`. Nested inputs are canonical JSON
inside frozen records. The damage adapter captures actual engine payloads and
raw normal/critical responses; the service pins resolved reports and provenance
for the final analyzed joint bundles. Provider content hashes include the actual
Champions battle-data and Pikalytics payloads when available, alongside the team
index version and full candidate definitions. Engine identity includes a content
hash of the local worker, simulator support, and compiled simulator/data code;
dex identity includes its existing content hash and commit.

Observed source input and effective Mega/switch calculation input remain
separate. Receipts carry hashed session/battle identity, lifecycle, sequence,
fingerprints, source generation, request/scenario revision, scenario overrides,
UTC creation/delivery times, and explicit diagnostic-only monotonic timing.
Pinned records include full effective own sets, analyzed joint bundles, weight
basis, HP observations and candidate intervals, resolved stats/stages/types,
item/ability provenance, field/side effects, queries, results, conditional KO
scope, assumptions, and unsupported mechanics. Public projection excludes raw
journals, screenshots, display names/nicknames, provider authors, local paths,
and arbitrary diagnostic/free text. Mechanical note codes remain available;
multi-hit details explicitly identify single-hit rolls and unmodeled total damage.

The existing inspector now explains outgoing damage and incoming threats using
the receipt's pinned context. Copy includes the inputs, output scope, and receipt
ID; the inspector offers structured JSON export. Incoming numbers support mouse
inspection and Enter; the existing Space-to-freeze shortcut remains intact.
Unknown spread/item/ability inputs stay unknown, including visible engine-default
assumptions. Configured field conditions and effective engine reports are
distinguished. A mathematical modifier trace is explicitly unavailable. Receipt
changes refresh an open inspector even when damage grid values are identical.
New captions/templates have translations in all nine non-English catalogs, with
matching placeholders; English remains the source language.

Only accepted, unfrozen controller calculations receive `presentation_delivered`
timestamps and recording offers. Rejected/late results, header refreshes, and
retained Updating frames do not create receipts. Updating retains the original
calculation and receipt together. Consecutive equivalent calculations reuse the
previous receipt; A → B → A and new-source generations are preserved. Equal
damage under different set assumptions produces distinct calculation keys.

`src/battle_helper/receipt_store.py` writes on a bounded background thread under
`user_root()/calculation_receipts`, outside the existing upload scan roots.
Live recording defaults on; View → Record local calculation receipts persists
an opt-out in `desktop.json`. Replay/self-check calculations are not automatically
written; explicit export still works while recording is disabled. Policy: 10 MiB
total, seven-day retention on writes, eight waiting jobs and a 2 MiB queue byte
budget including the active job. Exports are capped at 1 MiB; oversized records
fail explicitly rather than becoming partial reproducible documents. Pruning is
locked across processes; writes use flushed temporary files and atomic replacement,
with stale partial-file cleanup and previous-export preservation on replacement
failure. Disabled/write/drop status and counters are visible in the companion.
Preference, capture, queue, and disk failures do not discard valid analysis.

Validation ran with the dedicated Python 3.11 interpreter, local Node engine,
isolated `BATTLE_HELPER_HOME`, and offscreen Qt. Local asyncio socket creation
required the same outside-sandbox execution as Phase 0; no external/game
connection was made.

```powershell
$env:BATTLE_HELPER_HOME = Join-Path (Get-Location) 'tmp/showdex-phase1-home'
$env:QT_QPA_PLATFORM = 'offscreen'
$env:QT_QPA_FONTDIR = 'C:/Windows/Fonts'
$helperTests = Get-ChildItem tests/test_battle_helper_*.py | ForEach-Object { $_.FullName }
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest @helperTests `
  -q -ra -p no:cacheprovider --basetemp tmp/showdex-phase1-regression `
  --junitxml=tmp/showdex-phase1-results.xml
```

Result: **1,078 passed in 90.38 s; zero failures or skips** across the full
battle-helper test group. After final capture-failure, atomic-export, inspector,
and localization fixes, the focused command below passed **158 tests in 46.70 s**.
The final receipt module, including a real engine multi-hit case added afterward,
passed **29 tests in 3.06 s**, with no failures or skips. These are successive
runs, not additive counts of unique tests.

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest `
  tests/test_battle_helper_calculation_receipts.py `
  tests/test_battle_helper_ui_widgets.py tests/test_battle_helper_ui_analysis.py `
  tests/test_battle_helper_service.py tests/test_battle_helper_localization.py `
  -q -ra -p no:cacheprovider --basetemp tmp/showdex-phase1-final-focused `
  --junitxml=tmp/showdex-phase1-final-focused.xml
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest `
  tests/test_battle_helper_calculation_receipts.py `
  -q -ra -p no:cacheprovider --basetemp tmp/showdex-phase1-receipts-final `
  --junitxml=tmp/showdex-phase1-receipts-final.xml
```

New regression coverage exercises actual export/replay without current metadata
or dex loaders, selected normal/critical distributions and candidate envelopes,
deep immutability/privacy, schema/engine rejection, provider identity, same-damage
set changes, Mega/switch observed-versus-effective identity, accepted/rejected/
frozen/source-change deliveries, A → B → A deduplication, retained Updating,
capture/writer/preference failures, queue count/bytes, retention, atomic replacement,
upload exclusion, preference restart, keyboard inspection, Copy/export without new
engine requests, unchanged-grid inspector refresh, multi-hit limitations, and
ten-language captions/placeholders. Early new-test failures were corrected:
isolated metadata is optional, test delivery generations must match the gate,
and Space belongs to the existing Freeze shortcut. No unrelated suite failures
were found. `git diff --check` reported no whitespace errors.

Offline visual QA reused the existing screenshot grabber through the new
`scripts/capture_calculation_receipts_ui.py`. It runs real workers and produces
16 outgoing/incoming companion/detail pairs plus two compact overlays for
Singles/Doubles, English/German/Japanese/Simplified Chinese, at 420 px companion
width. Singles uses the snow fixture reduced to one active per side plus an
explicitly synthetic revealed Ice Beam because the isolated Singles fixture has
no incoming metadata. Inspected the resulting long localized details, unknown
inputs, wrapped explanations/export controls, status bar, and overlays.

```powershell
$env:BATTLE_HELPER_HOME = Join-Path (Get-Location) 'tmp/showdex-phase1-capture-home'
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/capture_calculation_receipts_ui.py
```

Captures and their manifest are ignored local artifacts under
`tmp/showdex-phase1-ui/`; no private recording was needed. This verifies offscreen
layout, not physical Windows DPI, actual screen painting, or live click-through.

Warm comparison used the preserved Phase 0 specs, isolated home, pinned dex,
two discarded warmups, and five measured requests per case. The recipe now
excludes the newly added receipt field from its numerical-result hash and accepts
an output filename; the original baseline JSON remains unchanged. Final timing
ran after screenshot generation finished:

```powershell
$env:BATTLE_HELPER_HOME = Join-Path (Get-Location) 'tmp/showdex-phase0-home'
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' `
  tmp/showdex_phase0_warm.py tmp/showdex-phase1-warm-final.json
```

- Recorded snow: median service **167.63 → 187.12 ms**; full worker
  **170.72 → 191.09 ms**.
- Synthetic Singles: median service **8.41 → 9.94 ms**; full worker
  **9.15 → 11.35 ms**.
- Synthetic Doubles: median service **165.89 → 177.02 ms**; full worker
  **169.09 → 180.17 ms**.

Input fingerprints, dex content hashes, and numerical output hashes match the
baseline for all three cases. An initial serialization implementation regressed
warm analysis substantially; projecting each input once and capturing provenance
only for the final damage bundles removed that avoidable overhead. Remaining
receipt capture adds measurable work; these five-sample offline medians are not
a startup, journal-ingestion, or screen-paint guarantee. Final numerical hashes:
snow `340f663dbfa545ee52fe846bc3ebd0288627b419143e4b85e0447a96a1c43ba9`,
Singles `fe970d51044986bd901e0078869fbbd34f3b7561a9dca040c6a1eed2cb8fd75c`,
Doubles `77fb3b8c5bc5a6e390e4dea84e15277c547a6a772237974be65b7ea013d0b311`.

Remaining limits: receipt replay requires a matching engine content identity;
modifier mathematics and total multi-hit damage are not synthesized. Crash-time
queued receipts may be lost because recording is best effort. No manual DPI/live
emulator validation, portable build, deployment, or sharing behavior change was
performed. The user subsequently approved proceeding from this checkpoint to Phase 2.

### Phase 2 evidence — 2026-10-10

Implemented pure roll inspection in `src/battle_helper/ui/damage_details.py`,
using the existing `CandidateDamage.distribution` and `crit_distribution`.
`HelperPresentation.result_for_cell()` associates outgoing and incoming detail
IDs with their exact accepted analysis results without parsing display strings.
The inspector now offers **Normal hit / Critical hit**, displays both ranges for
comparison, and shows the selected mode's HP/percentage range, individual damage
values grouped by multiplicity, actual roll count, and conditional KO roll counts.
The control is hidden for Speed details. Arrow keys switch modes; Copy names the
chosen mode and includes its rolls, conditions, scope, and original receipt ID.

KO counts use the selected candidate's pinned HP interval: the high bound gives
the worst case and the low bound the best case; a single HP value gets one count.
Unknown remaining HP does not produce a KO fraction. Normal fractions assume a
connecting non-critical hit; critical fractions assume a connecting critical hit
and explicitly are not critical-hit probabilities. Survival/substitute/interception
caveats remain visible. Candidate weights are not applied to selected-candidate
roll fractions. A separate per-mode cross-candidate envelope identifies how many
candidate ranges are available, preserves each candidate's own maximum HP,
includes known immune alternatives as zero damage without inventing a roll ladder,
and explicitly makes no population KO-probability claim. Unlisted alternatives
remain labeled.

Unavailable/empty critical distributions never borrow normal damage or multiply
it by 1.5. Status moves, immunity, unsupported mechanics, and multi-hit total damage
retain explicit unavailable/no-effect statuses; fixed/nonstandard distributions
keep their actual returned count. The main damage grid, survival panels, compact
overlay, observed snapshots, calculation requests, and receipts remain in their
existing modes. Toggling details does not submit analysis or record another
delivery. Retained Updating details use their original analysis and receipt.
Critical-only changes also refresh an open inspector if optional receipt capture
failed and the normal grid stayed identical. Updated `RollDistribution`'s docstring
to describe both hit modes and nonstandard returned counts accurately.

Added 26 caption/templates to all nine non-English catalogs and verified every
placeholder. Hit-control captions use “Normal hit” instead of overriding the
existing Pokémon type name “Normal”; ten-language tests explicitly guard this.
Existing Phase 1 receipt exports already contain both distributions, so no receipt
schema or engine change was needed.

Validation used the same isolated offline Python/Node/Qt setup as the prior phases.
The affected regression group passed **237 tests in 56.18 s**, with zero failures
or skips:

```powershell
$env:BATTLE_HELPER_HOME = Join-Path (Get-Location) 'tmp/showdex-phase2-home'
$env:QT_QPA_PLATFORM = 'offscreen'
$env:QT_QPA_FONTDIR = 'C:/Windows/Fonts'
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest `
  tests/test_battle_helper_damage_details.py tests/test_battle_helper_calculation_receipts.py `
  tests/test_battle_helper_ui_presentation.py tests/test_battle_helper_ui_widgets.py `
  tests/test_battle_helper_ui_analysis.py tests/test_battle_helper_ui_requests.py `
  tests/test_battle_helper_damage.py tests/test_battle_helper_engine.py `
  tests/test_battle_helper_singles.py tests/test_battle_helper_localization.py `
  tests/test_battle_helper_runtime_profiles.py `
  -q -ra -p no:cacheprovider --basetemp tmp/showdex-phase2-regression `
  --junitxml=tmp/showdex-phase2-results.xml
```

After final immunity-envelope, retained Updating, and keyboard coverage, the final
affected UI/receipt group passed **126 tests in 14.44 s**, zero failures/skips.
These successive runs overlap; their counts are not additive.

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest `
  tests/test_battle_helper_damage_details.py tests/test_battle_helper_calculation_receipts.py `
  tests/test_battle_helper_ui_presentation.py tests/test_battle_helper_ui_widgets.py `
  tests/test_battle_helper_ui_analysis.py `
  -q -ra -p no:cacheprovider --basetemp tmp/showdex-phase2-final `
  --junitxml=tmp/showdex-phase2-final.xml
```

New regression coverage includes duplicate and non-16 roll counts, exact/rounded/
unknown HP, bounded KO fractions, critical-data absence, status/immunity/unsupported/
multi-hit handling, partial candidate availability, candidate-specific HP percentage
bases, immune zero bounds, survival caveats, and ten-language captions. Real engine
checks execute in both Singles and Doubles and prove normal/critical differences;
separate and combined negative attacker Special Attack, positive defender Special
Defense, and Light Screen reduce normal damage while leaving critical rolls equal
to the neutral critical distribution. Qt tests exercise outgoing/incoming Copy,
keyboard mode selection, unchanged grid/overlay/observed fingerprints, unchanged
engine request count and request revision, no new receipt write, retained Updating,
and receipt-unavailable critical refresh. An early test assertion referenced an
overlay attribute that does not exist; it was corrected to verify its displayed
normal damage. No unrelated regression failure was found. Whitespace validation
passed with Windows CRLF handling.

Extended the existing offline capture script with `--compare-hits`. Generated and
inspected normal/critical outgoing/incoming details for Singles/Doubles in English,
German, Japanese, and Simplified Chinese at 420 px companion width: **32 companion/
detail pairs plus two compact overlays**, under ignored `tmp/showdex-phase2-ui/`.
Checked grouped-roll wrapping, translated controls, KO bounds and conditions,
receipt explanations, and Copy/export controls. Screenshot generation uses only
public fixture/synthetic inputs and real workers; it never starts a reader.

```powershell
$env:BATTLE_HELPER_HOME = Join-Path (Get-Location) 'tmp/showdex-phase2-capture-home'
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' `
  scripts/capture_calculation_receipts_ui.py --compare-hits --out tmp/showdex-phase2-ui
```

Repeated the same two-warmup/five-sample offline recipe after UI capture finished:

```powershell
$env:BATTLE_HELPER_HOME = Join-Path (Get-Location) 'tmp/showdex-phase0-home'
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' `
  tmp/showdex_phase0_warm.py tmp/showdex-phase2-warm.json
```

Compared with the final Phase 1 run, service/full-worker medians were snow
**187.12/191.09 → 192.89/197.05 ms**, synthetic Singles
**9.94/11.35 → 9.81/11.18 ms**, and synthetic Doubles
**177.02/180.17 → 173.59/177.10 ms**. Input fingerprints, engine/dex content hashes,
and all three numerical output hashes match Phase 1 and the original numerical
baseline. Roll inspection runs only when opening/changing details; no extra engine
request is made. These short repeated-board timings are not screen-paint or startup
latency measurements, and the small differences do not establish a speedup.

Remaining limits: critical outcomes are conditional inspections, not critical-hit
probabilities or full-turn simulation; multi-hit totals and mathematical modifier
traces remain unavailable. Offscreen captures do not replace manual Windows DPI
or live click-through validation. No emulator attach, portable build, deployment,
or sharing change was performed. **Phases 3–5 remain pending; stop for the user's
checkpoint before Phase 3.**
