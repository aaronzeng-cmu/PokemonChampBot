# Battle helper: feature plan and implementation handoff

Prepared 2026-09-12. Implementation started 2026-09-13; see
[status](#0-implementation-status-2026-09-13) for what exists, what is verified,
and what is still missing. Sections 1-12 remain the plan of record.

The native UI is implemented in `src/battle_helper/ui/` (the earlier UI brief and visual
reference are in git history before the December 2026 cleanup); live-reader integration
remains separately gated.

## 0. Implementation status (2026-09-17)

**Built: M0, M1, the headless part of M2, the offline part of M3, the offline native UI (U0–U4), and U5 journal ingress (replay + live follow).**
**Partially built: M4 trusted action-order inference. Not built: live 1.2.1 helper acceptance, damage inference and M4 scenarios, M5 hardening, M6 bot use.**

The helper runs from a battle *spec*, a recorded replay, or a direct-reader
journal (`--direct-journal` / `--ui --follow-direct-journal`). Live follow uses
the consumption clock and never attaches Frida. World-pending and empty-opponent
boards show HP/identity only; damage, speed and threats stay suppressed. The CLI
prints the speed panel, outgoing grid, incoming threats, survival summary,
condition strip, candidate teams and assumptions when both sides are present.
The native companion (`src/battle_helper/ui/`, PySide6 extra) shows the same typed
`HelperPresentation` beside the emulator. It is passive: nothing in
`src/battle_helper/` imports the action executor, and no code path sends input.

### Engine decision and its evidence

The calculator is the **pinned Pokémon Showdown Champions simulator itself**,
driven through a warm Node worker (`tools/champions_engine/engine_worker.js`)
behind the Python interface in `src/battle_helper/engine/`. This departs from the
plan's provisional `@smogon/calc` suggestion, and section 6 permits it: the spike
decides the engine. The reason is that Champions replaces the stat formula and
edits moves, items and abilities, so `@smogon/calc` would need a Champions data
layer that would then have to be validated against this same checkout anyway.
Driving the simulator makes the reference and the engine one artifact.

The **Champions stat system is now known exactly**, from
`data/mods/champions/scripts.ts` `statModify` with `Level Clause Mod` absent
(which is the case for Regulation M-C):

```text
hp    = base + points + 75
other = base + points + 20, then nature: trunc(stat * 110 / 100) or * 90 / 100
```

There is no level term and no IV term. Substituting `evs = 8 * points - 4` into
the cartridge level-50 formula reproduces every Champions value exactly, which is
what makes a conventional gen-9 engine usable as a cross-check. The reverse
direction is lossy and is reported rather than applied.

Spike results (`python scripts/battle_helper_engine_spike.py --report`):

| Check | Result |
|---|---|
| Stat formula vs simulator `statModify` | 5,511 rows (every base stat in the dex x 0-32 points x raised/neutral/lowered), 0 mismatches |
| Classic-EV bridge `8*points-4` | 0 mismatches |
| Damage ladders and Speeds vs simulator, 4 reviewed boards | 24 ladders, 0 mismatches |
| Context + full query batch latency | 24 ms mean, 41 ms max |
| Damaging moves needing a live context | 64 of 667, each flagged in the result rather than read off static base power |

The differential harness found one real bug worth recording: `getDamage` is not
side-effect free, because a resist berry (Chople Berry) reduces the hit *and
consumes itself* inside the calculation. Without restoring board state between
rolls, roll 1 got the berry and rolls 2-16 did not, producing a ladder no real
hit could deal. `tools/champions_engine/sim_support.js` now restores the board
before every roll, and `test_resist_berry_applies_to_every_roll_of_a_ladder`
holds it there.

### Spread data: in-game frequencies (added 2026-09-13)

The metagame fallback no longer guesses. Opposing sets are weighted by **real
in-game spread frequencies** from the Pokémon Champions Battle Data API
(`championsbattledata.com`), cached by `scripts/fetch_champions_battle_data.py`
and read by `src/battle_helper/providers/champions_battle_data.py`.

Source survey behind that choice:

| Source | Spreads | Population | Verdict |
|---|---|---|---|
| [championsbattledata.com](https://championsbattledata.com/api_guide) | Yes: top 10 stat-point spreads with percentages, plus natures with raise/lower, items, abilities, moves, teammates | **In-game ranked battles** | Primary. Documented JSON API, daily snapshots, CORS, static CSV mirrors |
| [Smogon chaos/moveset](https://www.smogon.com/stats/) | Yes, in stat points with percentages | Showdown ladder | Backup only. `gen9championsvgc2026regmb` exists; **no `regmc` in any month**, latest is 2026-08, so M-C should appear ~Oct 1 |
| [Pikalytics](https://www.pikalytics.com/) | **No** | Tournament + ladder | Usage, teammates and featured rosters only. Its M-C pages carry no spread text and its API does not expose spread distributions |

`pikalytics_meta.py`'s `top_evs` regex targets prose that does not exist for this
format, which is why the cache has `top_evs: null` for all 294 species. That is a
source limitation, not a parser bug.

What the integration guarantees:

* Candidates from this source are the only ones allowed `weight_basis="usage_frequency"`,
  so a KO probability is finally backed by frequencies rather than decoration.
* The two opposing slots are combined as a product of marginals, because the
  upstream data says nothing about their correlation. Every bundle carries
  `assumes_independent_spreads_across_slots`.
* Only ten spreads are published per species, which covers a mean of **46%** of
  the population across the 84 species cached (range 12% for Archaludon to 88%
  for Pawmot). That coverage is reported with every probability — "16% KO if it
  connects (weighted_candidates, covering 12% of observed spreads)" — and a KO is
  never called guaranteed on a partial population.
* Natures and spreads are separate marginals upstream, so the pairing is modelled
  and labelled. The modal nature is used unless it lowers a stat the spread
  invests eight or more points in, which no real set does; then the most-used
  nature that avoids the contradiction is chosen and says so.
* Season `M6` is Regulation M-C. Confirmed 2026-09-14: the in-game snapshot
  includes Rillaboom and Baxcalibur, both newly legal in M-C (ranked window
  2026-09-09 to 2026-12-02). The fetcher still records
  `--regulation-confirmed MC` explicitly.
* Mega formes are included when a Mega stone is used at least 10%. Charizardite
  Y at 95% is calculated as Mega Charizard Y; Charizardite X at 3.7% is not.
  The engine applies the Mega ability (Drought, not Blaze).

Measured effect on the Reg M-C fixture: Sneasler's effective Speed moved from 140
(zero investment) to 172 (its 47%-used `2/32/0/0/0/32` spread), which flipped a
false Speed tie with Kingambit into a correct 32-point loss.

**Bonus validation.** The API displays every species at zero investment and a
neutral nature, which under the Champions formula is exactly `base + 75` for HP
and `base + 20` otherwise. All 79 species with published base stats agree, with
zero mismatches — the first check of the stat formula against the *game* rather
than the simulator. It covers only the zero-investment baseline, so
screenshot-confirmed stat screens are still needed for nature rounding and
invested spreads. Independently, [ChampDex](https://champdex.com/guides/stat-points)
documents the SP-to-EV rule as the official HOME transfer rule ("first SP = 4 EVs,
each additional 8"), matching the `8 × points − 4` bridge derived from the mod source.

### Verified commands

```bash
conda activate PokemonChampBot

# Build the pinned dex bundle and the differential fixture (pinned engine in vendor/showdown-engine)
python scripts/refresh_battle_helper_data.py --dex --reference --index --report
python scripts/refresh_battle_helper_data.py --format singles --dex

# Metagame and public-team inputs for the index (networked; current regulation)
python scripts/fetch_pikalytics_meta.py --top 50
python scripts/fetch_md_competitive_teams.py                 # or --helper-manifest-only (no network)

# Cache in-game usage and spread frequencies (the only networked step)
python scripts/fetch_champions_battle_data.py --limit 80
python scripts/fetch_champions_battle_data.py --all          # all 266 species, ~2 min

# Analyse one board, or step a recorded replay
python scripts/run_battle_helper.py --spec tests/fixtures/battle_helper/board_reg_mc_turn4.json
python scripts/run_battle_helper.py --spec tests/fixtures/battle_helper/board_recorded_snow_ninetales.json
python scripts/run_battle_helper.py --replay tests/fixtures/battle_helper/replay_three_turns.jsonl --all
python scripts/run_battle_helper.py --direct-journal logs/direct_reader/SESSION --json
python scripts/run_battle_helper.py --ui --direct-journal logs/direct_reader/SESSION
python scripts/run_battle_helper.py --ui --follow-direct-journal logs/direct_reader/SESSION

# Tests
python -m pytest tests/test_battle_helper_*.py tests/test_direct_policy_source.py tests/test_battle_helper_direct_ingress.py -q

# Mechanics compatibility spike
python scripts/battle_helper_engine_spike.py --report

# Tests: 160 passing
python -m pytest tests/test_battle_helper_*.py -q
```

### What exists

| Area | Module | State |
|---|---|---|
| Provenance-tagged inputs | `contracts.py` | `Fact` with provenance/lifetime/evidence, `PokemonState`, `BattleSnapshot` with a context fingerprint, `SetCandidate`, `TeamHypothesis`, `CandidateBundle`, `Correction`, `Scenario` |
| Result models | `results.py` | roll distributions, KO scope, feasibility, speed profiles/relationships, survival, assumptions, `AnalysisSnapshot` |
| Champions stats | `stats.py` | exact formula, stat-system tagging, spread validation, classic-EV bridge, displayed-HP inversion |
| Pinned dex | `dex.py` + `dump_champions_dex.js` | species/moves/items/abilities/natures/type chart + format legality, pinned to a Showdown commit |
| Engine | `engine/` + `engine_worker.js` | warm worker, request ids, timeouts, restart supervision, generation-guarded contexts, stats/damage/speed/priority/moveinfo ops |
| Speed | `speed.py` | effective Speed, candidate intervals, ties, priority brackets, Trick Room, action order |
| Damage | `damage.py` | per-candidate ladders, KO scope, envelopes, feasibility separated from damage |
| Live sources | `observation_adapter.py` | tracker adapter (placeholder-aware), direct-reader adapter (fails closed), replay/manual sources, freeze |
| Public teams | `providers/`, `team_index.py` | offline corpus incl. incomplete teams, dedup, roster matching, contradiction rules, metagame fallback |
| In-game spreads | `providers/champions_battle_data.py` | real spread/nature/item/ability frequencies, weighted joint bundles, coverage reporting |
| Orchestration and view | `service.py`, `render.py` | one analysis snapshot per board, text panels, compact speed strip |

### Deliberate departures from the plan

* **Engine**: the Champions simulator instead of `@smogon/calc`, for the reason above.
* **Team cache**: the index is rebuilt from local files (50 pastes + 144 tournament
  rosters, ~6 ms) instead of SQLite. SQLite becomes worthwhile when the corpus is
  fetched at full size; the interface does not change.
* **Bundles, not per-Pokémon sets**: a candidate assignment covers a whole
  opposing side at once, because Beads of Ruin and similar abilities change what
  the *partner's* attack does. Mixing per-Pokémon favourites would describe a
  board nobody is playing.

### Known gaps and limitations

1. **In-game validation is partial.** The engine agrees with Showdown's Champions
   implementation exactly, and the zero-investment stat baseline agrees with
   in-game displayed values across 79 species. Invested HP now also matches a
   recorded HUD (Milotic 202, Incineroar 200). Nature rounding on a summary
   screen and a fully labelled damage event (exact max HP on the target) are
   still open.
2. **Offline UI is landed; live UI is not.** PySide6 6.9.1 is an optional extra
   (`requirements-ui.txt`). `python scripts/run_battle_helper.py --ui --spec …`
   opens the 480 px companion. Text/JSON CLI still runs without Qt. Overlay
   click-through, 125/150% DPI, and emulator attach still need a manual Windows
   session with the game open. Do not claim live-tested.
3. **Live feeds are untested against a live feed.** `TrackerSnapshotAdapter` is
   tested against fakes that mirror the real `BattleLogState`/`MonPerspective`
   structures, and `DirectStreamSnapshotAdapter` is written against the published
   shadow contract while the direct-reading migration is still in progress. Its
   field mapping needs revalidation at the migration's completion gate.
4. **Spread coverage is partial and slot correlation is unknown.** The in-game
   source publishes ten spreads per species, a mean of 46% of the population, and
   nothing about how the two opposing slots correlate. Both limits are reported
   with every number rather than hidden. Species outside the cache still fall back
   to zero investment, which makes damage dealt to them an over-estimate and
   damage from them an under-estimate; the assumptions panel says so.
5. **Corpus provenance.** Under M-D the index reads `teams/reg_md_competitive/`
   (528 Showdown-validated teams from MetaVGC, Limitless and Pokepaste). Its
   `manifest.json` records each team's `spread_basis`: only 7 are published
   pastes; 516 Limitless open team sheets and 5 partial pastes had stat points
   filled in by the fetcher's heuristic, so the helper drops those spreads and
   reports them missing (`inferred_spreads_dropped`). VGCPastes has no M-D tab
   yet; its pool in `teams/opponents/` is older (the M-A tab) and is used only
   when no competitive corpus exists for the current regulation.
6. **Displayed HP rounding is unverified**, so a percentage widens across
   floor/round/ceil. Verifying the in-game rule would narrow every KO estimate.
7. **Partial inference (M4).** Trusted equal-priority action order now filters
   complete joint candidate bundles, keeps random Speed ties possible, and feeds
   the retained posterior to both Speed and damage. Confounded evidence is kept
   without narrowing, and an all-candidate contradiction restores the prior set
   rather than inventing an impossible stat. Meta inference considers all ten
   published per-species spreads through a wider 24-bundle pool before the
   four-build damage/display cap, preserving every marginal spread at least once
   when the budget permits. Sampled subtitle order is hard evidence only when the
   native world turn anchors both moves to the same turn. There is still no damage-based
   narrowing, scenarios, switch preview, or action-pair comparison. The heuristic
   `damage_eval`/`observation_tracker`/`belief_state` helpers were deliberately
   *not* reused for calculation, as section 4 requires.
   The capture reliability split was audited in BATTLE_HELPER_EVIDENCE_AUDIT.md
   (removed in the December 2026 cleanup; see git history).
8. **Matching is interpretable, not calibrated.** Hypotheses carry categories and
   reasons; no posterior probabilities, and a probability is only quoted for a
   single candidate or for bundles whose weight has a frequency basis.
9. **Multi-hit moves** report one hit's ladder with a note. Fixed-damage and
   variable-power moves are computed in the live context and flagged.

### Suggested next steps

1. Compare the engine against screenshot-confirmed in-game stat screens and
   more damage events (gap 1). Invested HP and one resisted hit are now
   reviewed (`board_recorded_snow_ninetales.json`); nature rounding on a
   summary screen is still missing.
2. Add the PySide6 side panel over the existing view models, then the compact
   overlay and window-following behaviour (rest of M2). **Done (U0–U4).**
3. Wire `DirectStreamSnapshotAdapter` to helper packets from the recorder journal
   (`direct_ingress`). **Done for replay/follow.** Remaining: a live 1.2.1/3796
   session (leads + switch + target screen) and opponent identity still cannot
   come from memory.
4. Helper-owned public-team fetch that retains incomplete teams and preserves
   original spread text (rest of M3).
5. M4 inference, starting with action-order constraints from a trusted ordered
   event sequence.

## 1. Product decision

Build a local Windows companion for manual Pokémon Champions doubles play. It
follows LDPlayer and explains speed order, outgoing/incoming damage, and plausible
opponent sets. Its analysis engine should later be usable by bot decision code.

Start this work **after the direct-reading migration** reaches its agreed
completion gate. Suggested future branch: `codex/battle-helper`. Do not create
the branch from the current unfinished migration work or silently change the
supported format. Start from the agreed migrated baseline and record its commit.

The repository targets `CURRENT_REGULATION` (Regulation M-D since 2026-12-05; the helper moved
with it). Reconfirm the target regulation when it changes; external sites may lag or lead.
This feature is an observer and adviser. Its launcher must not initialize policy
execution, calibrated taps, or a second reader attached to the same game.

The central product rule is: **precise calculations can have uncertain inputs**.
A matching published roster supplies candidate sets, not proof of the opponent's
stats. Show the assumption and alternatives beside the result.

## 2. Features and priority

### First useful release

1. **Four-Pokémon speed view.** Show our known Speed, opponent candidate ranges,
   faster/slower/tie/uncertain relationships, and relevant modifiers. Distinguish
   effective Speed from the action order for a selected pair of moves.
2. **Outgoing damage grid.** For each of our two active Pokémon, show its four
   moves against each opposing slot: HP/percentage range, conditional KO chance,
   immunity or failure explanation, and which opponent assumption is selected.
   Show both targets together for spread moves and flag ally damage where relevant.
3. **Incoming damage and survival.** Show revealed opposing attacks first, then
   clearly labeled plausible attacks from candidates. Answer “can this Pokémon
   survive?” as readily as “can this move KO?” Keep possible moves separate from
   revealed moves; common usage is not evidence that a move is present.
4. **Public-team matching.** Search a cached corpus using the six-slot preview,
   then refine using revealed forms, moves, abilities, and items. Display up to
   three leading candidates, source links, match reasons, and missing spreads.
5. **Metagame fallback.** Use several plausible, format-compatible sets when no
   convincing team match exists. Offer a selectable “most common spread” view,
   plus a range across candidates. Do not fabricate a complete set by presenting
   independent top item/move/spread marginals as a published build.
6. **Battle condition strip.** Weather, terrain, Trick Room, Tailwind, screens,
   status, boosts, and revealed item/ability changes. Show remaining turns only
   when the start and duration are established; otherwise show an interval or `?`.
7. **Corrections and assumptions panel.** Import our current team, enter exact
   displayed stats, correct slot identity/HP/conditions, pin or reject a candidate,
   and undo changes. Distinguish an observed correction from a hypothetical edit.
8. **Trust and usability controls.** Data age, offline/stale status, freeze view,
   hide/show shortcut, compact layout, font scaling, and explicit interaction mode.

### High-value second release

- **What-if scenarios:** preview Mega evolution, Protect, a switch-in, speed
  control, Helping Hand, weather, terrain, or a boost without changing live state.
  Identify unsupported mechanics instead of silently producing ordinary damage.
- **Speed and damage inference:** narrow candidate sets from clean observed move
  order and isolated damage events. Explain the evidence behind each narrowing.
- **Doubles action-pair comparison:** compare two selected actions, focus fire,
  spread attacks, likely redirection, and survival before acting. This is more
  valuable than independently ranking each Pokémon's highest damage move.
- **Switch matchup preview:** show incoming damage against available reserves and
  entry effects. Respect known/unknown switch legality.
- **Replay and post-battle review:** scrub recorded analysis, inspect which
  assumptions were wrong, and export a compact local battle report.
- **Team-preview assistance:** likely opposing leads, possible brought four, and
  threats to our roster. Six preview members are not six participating Pokémon.

### Defer until the foundation is reliable

Automatic best-move advice, full lookahead, learned opponent action prediction,
win-probability claims, bot integration, cloud accounts, broad format support,
and packaged installers. No LLM is needed in the live calculation path.

## 3. Overlay layout and manual workflow

Prefer a **PySide6 native companion**, initially a dockable side panel, followed
by a compact transparent overlay. This fits the existing Python application and
offers native window behavior without introducing a full web application stack.
Qt documents always-on-top and input-transparent window flags; actual LDPlayer
behavior must still be tested on Windows. See [Qt window flags](https://doc.qt.io/qt-6/qt.html)
and [translucent widgets](https://doc.qt.io/qt-6/qwidget.html).

Proposed arrangement:

```text
LDPlayer game viewport                     Companion panel
                                           Turn / feed age / format
Small speed strip near viewport edge       Outgoing | Incoming | What-if
  Our left  >? Opp left                     Selected attacker + four moves
  Our right <? Opp right                   Target L range | Target R range
                                           Conditions and survival alerts
                                           Candidate team / source / alternatives
                                           Expand: assumptions and corrections
```

The speed strip is a compact summary; the expanded view compares all four active
Pokémon. Avoid a dense full-screen overlay or covering game buttons. Attach to
the selected emulator window/client rectangle, not a fixed desktop coordinate.

At launch, select/confirm our team and format, load local caches, and subscribe to
the migrated observation stream. At preview, show team candidates. During battle,
refresh on coherent state changes. A user can inspect a move, pin a set, or open
a scenario without losing their place in the game.

Default overlay mode is input-transparent and does not take focus. Editing uses
a separate interactive panel or explicit toggle. Verify window movement, resize,
100/125/150% DPI, multiple monitors, minimization, fullscreen behavior, reconnect,
and the hide/show shortcut. Fall back to a normal side panel if transparent mode
is unreliable. Desktop screenshots may contain the overlay; preserve the existing
emulator capture source and test against feedback into perception.

## 4. Repository reuse and boundaries

Read [AGENT_HANDOFF.md](AGENT_HANDOFF.md),
[DIRECT_READER_HANDOFF.md](DIRECT_READER_HANDOFF.md), and
[architecture_map.md](architecture_map.md) again at implementation time. The
following findings describe the inspected 2026-09-12 worktree, not a frozen API.

- `src/cv_bridge/direct_observation.py` and `direct_hud_adapter.py`: reuse migrated,
  validated values and their ownership/freshness metadata. Currently shadow-only;
  this plan does not promote them.
- `src/cv_bridge/state_tracker.py`: reuse battle identity, active/bench tracking,
  event interpretation, and team-profile integration through a public read-only
  snapshot interface. Export richer facts before lossy policy tensor encoding.
  Existing placeholder HP/defaults must not become exact calculator inputs.
- `src/cv_bridge/battle_event_pipeline.py`: reuse accepted event identity and
  deduplication. Historical UI browsing must not replay old damage into live state.
- `src/doubles/teams/fetch_sources.py`: existing VGCPastes CSV and raw Pokepaste
  fetching is a starting point. Its current filter requires EVs and replica status;
  the helper should also retain incomplete public teams with missing fields explicit.
- `src/doubles/teams/pikalytics_meta.py`: existing M-C fetch/parser stores source
  URLs, usage data, one top spread, and featured sets. Extend schema and fixtures
  for multiple spreads and explicit source populations where available.
- `src/doubles/planning/meta_database.py` and `spread_priors.py`: reuse loading,
  species normalization, and cached fallback concepts. Disable synchronous live
  fetching in the battle hot path. Audit missing-data defaults and normalization.
- `src/doubles/planning/belief_state.py`: reuse concepts, not its unmodified
  confidence behavior. Current marginals and sampling do not preserve complete
  public-team correlations. `update_speed_floor` also heuristically increases
  Scarf certainty at a numeric threshold; that is unsuitable evidence here.
- `src/doubles/planning/observation_tracker.py`: its current speed update compares
  available stats/base stats at turn changes rather than proving action order.
  Implement real event-based constraints before using this in the helper.
- `src/doubles/planning/damage_eval.py`: currently uses a midpoint, fallback score,
  fixed `MEGA_DAMAGE_BOOST = 1.4`, and rough reverse-defense buckets. These are
  not a reliable basis for displayed damage rolls or exact spread inference.
- `src/doubles/teams/champions_format.py`: currently infers legacy EVs by size and
  converts with division/rounding. Preserve original stat-system provenance;
  silent conversion cannot support an “exact imported stats” label.
- `src/doubles/battle/move_order.py`: primarily canonical move-slot/action mapping,
  not a complete battle Speed/action-order engine despite its name.

Do not redesign the `(39, 25)` policy tensor or the two 107-entry action masks
for this UI. The helper owns a separate, richer analysis representation.

## 5. Data contract and architecture

```text
Existing single observation owner -> validated tracker snapshot + accepted events
                                      |
                                      v
                              Helper snapshot adapter
                                      |
Public team/meta cache -> candidate beliefs -> speed and damage service
                                      |                  |
Manual corrections / scenarios -------+             analysis snapshot
                                                         |
                                                  PySide6 UI / replay
                                                         |
                                              future read-only bot adapter
```

Suggested module layout; create only what the current milestone requires:

```text
src/battle_helper/
  contracts.py             # versioned facts, candidates, scenarios, result models
  observation_adapter.py   # tracker-facing read-only adapter
  service.py               # snapshot orchestration and bounded computation
  stats.py                 # explicit stat-system normalization
  speed.py                 # effective Speed and action-order scenarios
  damage.py                # calculator interface and result aggregation
  team_index.py            # normalized corpus and roster lookup
  inference.py             # candidate updates and evidence constraints
  providers/               # adapters around existing source fetchers
  replay.py                # identical analysis path on recorded inputs
  ui/                      # native window, panels, view models
tools/battle_calc/          # pinned TypeScript/Node calculator worker, if selected
scripts/run_battle_helper.py
scripts/refresh_battle_helper_data.py
tests/test_battle_helper_*.py
tests/fixtures/battle_helper/
```

Use immutable/versioned messages with these concepts:

- `BattleSnapshot`: schema version, battle/session ID, sequence, turn/phase,
  monotonic capture time, integrity/coverage, format/ruleset hash, active mappings,
  preview/brought/bench state, and accepted event IDs.
- `Fact[T]`: value or unknown, stable entity ID, provenance, evidence ID/time,
  validity, uncertainty/interval if relevant, and lifecycle/invalidation rule.
  Separate observed, own-team-profile, manual, inferred, and scenario provenance.
- `PokemonState`: stable roster identity distinct from active slot; original and
  current form/types/item/ability, revealed moves, boosts/status, and HP evidence.
  Opposing displayed HP percentage is an interval, not known maximum HP.
- `SetCandidate`/`TeamHypothesis`: complete or partial original set, stat-system
  tag, derived stats, source URL/date/hash, completeness, weight semantics,
  supporting/contradicting evidence, and a retained unknown/custom alternative.
- `AnalysisSnapshot`: input sequence, candidate/cache version, calculator version,
  scenario ID, result distributions/bounds, unsupported cases, and explanations.

No inference mutates tracker facts. A hypothetical scenario is an overlay on a
snapshot. A manual factual correction has explicit scope, undo, and conflict
handling: a fresh contradictory observation surfaces the disagreement rather
than silently overwriting either. Corrections expire on the appropriate switch,
battle end, or roster revision; hypotheses reset between battles by default.

Different facts have different lifetimes: a revealed move can remain known for
the battle, while current HP/slot ownership requires fresh evidence. Invalid or
disconnected input immediately disables affected live claims. Retained historical
results must be visibly frozen/stale. Unknown does not mean zero or neutral.

Keep fetching, parsing, and calculator work off the GUI thread. A single owner
publishes coherent tracker snapshots; use an in-process subscription initially if
available, or a bounded local IPC stream when the reader/tracker is a separate
process. Do not read its mutable private dictionaries concurrently. Coalesce old
work, reject out-of-order calculation results, and never mix two snapshot versions.

## 6. Stat and calculator correctness

First implement a **Champions mechanics compatibility spike**, before polishing
the overlay. The repository's 32-per-stat/66-total conventions and legacy import
conversion are implementation assumptions to validate against the chosen ruleset
and in-game displayed stats, not evidence of calculator compatibility.

Every imported spread must be tagged as Champions stat points, classic EV/IV,
explicit final stats, or unknown. Preserve raw text. Do not guess the system solely
because numbers fit a range, silently repair an illegal spread, or turn omitted
fields into confirmed zeros. Validate level, nature, stat limits, form and dex
version. Ambiguous records can help match a roster without supplying exact stats.

Recommended starting engine: a **pinned `@smogon/calc` worker behind a Python
interface**, with Champions-specific adaptation verified by tests. The upstream
package exposes rolls, ranges and field-aware calculations and supports custom
data layers; that does not itself prove complete Champions compatibility.
See the [official calculator repository](https://github.com/smogon/damage-calc).

The spike must compare its behavior with the pinned
[Showdown Champions implementation](https://github.com/smogon/pokemon-showdown/tree/master/data/mods/champions)
and selected screenshot-confirmed in-game cases. Check the installed package,
not only upstream master. Validate raw-stat handling, nature/rounding, forms,
changed move/ability data, and damage modifiers. If necessary, write a small
explicit adapter or narrowly scoped patch with attribution; record every deviation.
Do not assume selecting Gen 9 or scaling conventional EVs is sufficient.

Keep the worker warm, batch requests over JSON-lines stdin/stdout, use request IDs,
timeouts and restart supervision, and reserve stdout for protocol messages. This
avoids a process launch per move and lets both UI and future bot use one engine.
If the installed Python calculator proves equally complete in the spike, it may
replace the worker through the same interface; document the evidence for selection.

Required first-release coverage includes:

- Full damage-roll distributions where supported, appropriate type/STAB and
  immunity rules, physical/special stats, boosts, burn, items and abilities.
- Weather, terrain, screens, spread targeting, ally modifiers, and actual Mega
  form/stat/ability changes rather than a generic damage multiplier.
- Protection, redirection and priority-blocking context as separate feasibility
  information; a damage result alone does not prove an attack reaches its target.
- Current HP, fixed-damage/variable-power moves, multi-hit behavior, and common
  format mechanics either explicitly supported or labeled unavailable.
- No double application of modifiers when input stats already reflect boosts or
  form changes. Store raw stats and modifiers separately.

For uncertain opponents, calculate per complete candidate. Report the selected
candidate result and the envelope across supported candidates. If weights are
defensible, compute `P(KO | assumed move connects, candidate model)` by summing
each candidate's roll probability times its weight. Keep accuracy, Protect,
redirection and the probability of surviving to act separate. Uncalibrated match
scores must not become real-world KO probabilities.

Convert displayed opponent HP to candidate-specific compatible HP intervals using
verified display rounding. If rounding is unverified, widen the interval and
withhold precise KO odds. “Guaranteed across modeled candidates” is distinct from
guaranteed against an unknown set. Do not sum independent maximum rolls to claim
a guaranteed double-target KO; action order and intermediate effects matter.

## 7. Speed relationships and evidence inference

Compute effective Speed from validated stats, stages, status, items, abilities,
field and side effects using the pinned format's ordering and rounding rules.
The basic panel compares equal-priority ordinary moves. The selected-action view
also handles priority brackets, Trick Room, ties, and order-changing mechanics.
Trick Room is not permission to reverse the entire action list.

For candidate distributions, derive faster/tie/slower mass where weights have
meaning, otherwise show possible ranges and scenario counts. Keep ties possible;
one observed action order is not proof of a strict Speed inequality.

Later inference must use a trusted ordered event sequence and the conditions at
the moment of action. Require known move priority and account for ties, mid-turn
speed changes, forced order, switching, Mega changes, and item/ability activation.
If those conditions are unresolved, retain the evidence without narrowing stats.
Reconstruct effective-Speed constraints per candidate before deriving raw Speed
bounds. Never conclude Scarf solely from an absolute Speed threshold.

For damage-based narrowing, replay the candidate calculation against the observed
HP interval and all relevant contexts. Skip ambiguous sequences involving multiple
hits/attackers, recoil, healing, residuals, unobserved crits or unknown modifiers
unless explicitly modeled. Inconsistent observations should trigger an uncertainty
report and recoverable candidate reset, not eliminate every plausible opponent.

## 8. Published teams, priors and matching

### Source strategy

1. **Our team and user-pasted opposing teams:** first-class offline import and
   editing. For our team, reconcile imported values with verified displayed stats.
2. **Existing VGCPastes/Pokepaste pipeline:** primary public corpus bootstrap.
   Preserve team IDs, source dates, replica labels and missing stat fields.
3. **Pikalytics:** primary existing meta provider. Its homepage exposes
   usage and tournament teams. The M-D cache (`teams/meta/pikalytics_reg_md.json`,
   59 species) carries no data date or spreads yet.
   See [Pikalytics](https://www.pikalytics.com/).
4. **MunchStats:** useful optional provider; its source documents format/rating
   JSON, spread-context data and VGCPastes search/raw-paste routes. Verify live
   response schemas and availability before depending on them. It may expose the
   same underlying corpus, so do not count it as independent confirmation.
   See [MunchStats source and API documentation](https://github.com/PizzaTimeJoshua/munchstats).
5. **Direct Showdown usage data:** later fallback if a matching format/time window
   exists. Simulator ladder, in-game usage and tournament selection are different
   populations and must remain labeled.

Provider acceptance tests must distinguish full sets with spreads from open team
sheets containing only moves/items/abilities. A public team without stats is still
valuable for matching; borrow missing stats from labeled priors, never call them
published exact stats. Tournament win rate is not opponent set probability.

Refresh outside battles or in a background worker. Use local SQLite for normalized
teams/sets and source metadata, with raw payloads in a bounded local cache; small
frozen JSON fixtures belong in tests. Start with manual refresh plus configurable
daily freshness, conditional requests when available, throttling, backoff, response
size limits and stale-cache fallback. A malformed/empty response must not replace
the last good dataset. Follow provider access guidance and retain attribution.

Pin each battle to a cache version. Offer refreshed data for the next battle,
rather than changing assumptions halfway through a turn. No network call should
be needed to show current speed/damage. Store generated caches/logs in ignored
paths, without overwriting the existing training opponent pool.

### Candidate matching algorithm

1. Canonicalize names and eligible forms with ruleset-aware identity handling.
   Preserve original versus Mega/transformed forms and stable roster identities.
2. Index teams by format and unordered six-member roster fingerprint. Use a
   species inverted index for partial previews and nearby-roster candidates.
3. Group identical complete builds by normalized content hash while retaining
   all source links; different spreads under the same roster stay separate.
4. Rank by roster compatibility, then observed moves, original/current items and
   abilities, forms, and later trustworthy speed/damage constraints. Treat an
   observed revealed move as membership evidence, not a known moveslot index.
5. Eliminate only hard contradictions from reliable evidence after accounting
   for item loss/exchange, ability changes, copied moves and transformations.
   Uncertain preview identity should soften a match, not delete the true team.
6. Keep an explicit custom/unlisted hypothesis. Team evidence updates a joint
   roster hypothesis; preserve correlations between members and brought-four
   choices rather than mixing six independent favorites.
7. Return candidate sets, coverage/completeness, evidence explanations and an
   unknown alternative. Initially show match categories/ranking, not arbitrary
   “95% match” numbers. Calibrated posterior probabilities are later work.

Start with interpretable rule-based ranking. For later probabilistic inference,
use `weight(team | evidence) ∝ prior(team) × likelihood(evidence | team)` with
deduplicated evidence and an unknown-team component. Source duplication and
repeated UI frames must never multiply confidence. Public-data frequency is only
a biased prior; assess confidence calibration on held-out complete teams.

When there is no useful public match, use complete correlated meta/pool sets if
available, then several legal spread/archetype scenarios. Expose marginal-derived
combinations as modeled assumptions. If a provider supplies only one top spread,
display that limitation and retain broad compatible bounds rather than inventing
alternative frequencies. Observations override assumptions field by field.

## 9. Implementation sequence and acceptance gates

These are ordered reviewable milestones, not calendar estimates. Unknown mechanics
and data quality should determine scope before assigning dates.

### M0 — Baseline and contracts

Confirm migration completion, source-of-truth snapshot API, chosen regulation,
our team stat completeness, and the new branch baseline. Inventory promoted versus
unknown fields. Specify contracts and assemble small reviewed replay fixtures.

**Done when:** offline snapshots preserve provenance, stable ownership, missing
values and lifecycle; helper startup cannot reach an input executor. Display-only
analysis may use validated facts even when command legality is unknown. It must
not turn helper readiness into bot command authority.

### M1 — Trustworthy offline speed and damage

Run the Champions engine spike; pin dependencies/dex and write the stat adapter,
speed engine, calculator interface and baseline result explanations. Use manual
complete sets and fixtures before automatic inference.

**Done when:** final stats match selected in-game stat screens; supported mechanics
match pinned reference rolls and reviewed battle cases; ties, uncertainty and
unsupported mechanics are represented without silent approximations.

### M2 — Playable companion using manual teams

Build the side panel, own-team import, four-Pokémon speed view, outgoing/incoming
damage, conditions, stale state, and corrections. Wire replay then the migrated
read-only stream. Add the compact overlay and window-following behavior.

**Done when:** one recorded battle can be replayed end-to-end, and a manual live
battle can be followed without game-button obstruction, focus theft or stale
slot results. A missing condition produces a visible assumption/unknown result.
This is the first usable increment even before automatic team discovery.

### M3 — Public teams and metagame fallback

Wrap the existing fetchers, add explicit format/stat metadata, cache/index/dedup,
candidate ranking and alternate set selection. Extend Pikalytics beyond one top
spread where the source supports it; add MunchStats only if it supplies needed
coverage through a verified interface.

**Done when:** full-roster, partial-preview, same-roster/different-spread, missing
stats, custom-team, wrong-format and offline fixtures all behave correctly.
Matching never upgrades inferred opponent stats to observed facts.

### M4 — Evidence refinement and scenarios

Add conservative action-order and damage constraints, evidence explanations,
scenario copies, Mega/field changes, switch preview and selected action pairs.
Implement pair calculations only after single-attack correctness is established.

**Done when:** controlled evidence narrows a known candidate set, confounded
evidence does not, contradictory observations remain recoverable, and scenarios
cannot mutate the live state. Sequential effects are modeled or clearly excluded.

### M5 — Hardening and manual release

Replay failure/lifecycle cases; bound cache/log/queue sizes; add worker recovery;
measure latency; perform DPI/window tests and natural-battle acceptance. Document
launch, refresh, offline replay, assumptions, supported mechanics and recovery.

**Done when:** disconnect/restart/battle transition never leaves apparently live
old results, cached offline play works, and the user can launch it reproducibly
from the `PokemonChampBot` conda environment. Update the current handoff with
verified commands and remaining gaps, not only planned commands.

### M6 — Optional bot consumption

Expose the same versioned analysis service to an opt-in shadow evaluation adapter.
First log candidate damage, speed, uncertainty and explanations beside existing
policy choices. Then evaluate ranking/decision changes against a frozen baseline.
If training inputs change, version datasets, encoders and checkpoints together.

**Done when:** reproducible evaluation demonstrates benefit without changing
canonical action legality/decoding. Any future control work is separately scoped;
this manual-helper feature does not itself enable action execution.

## 10. Verification and performance targets

Use Python 3.11 from `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe`.
These are planned validation categories, not tests already run for this feature.

- **Stats/mechanics:** Champions points vs classic EVs; exact displayed stats;
  nature rounding; base/Mega variants; spread moves with changing target count;
  immunities; weather/terrain/screens; modifiers and common exceptional moves.
- **Speed:** equal/overlapping ranges; priority vs raw Speed; Trick Room; Tailwind;
  paralysis; Scarf/ability activation; switch reset; mid-turn changes; one observed
  order retaining the possibility of a tie.
- **Inference:** duplicated sources/events; modified public sets; incomplete team
  sheets; wrong regulation; missing spread frequency; correlated sets; unlisted
  teams; item change; illusory/copied identity where legal; no hypothesis collapse
  from ambiguous damage or stale observations.
- **Integration:** partial reads, reset/reconnect, reused slot identities, history
  browsing, user overrides, slow calculator, worker crash, out-of-order results,
  provider failure and malformed imports. Import URLs accept only configured
  provider hosts and bounded text payloads; do not execute paste contents.
- **Live UI:** focus/click behavior, DPI, movement, minimize, visibility shortcut,
  stale display, compact readability, and isolation from emulator screenshots.
- **Useful evaluation metrics:** matching top-k recall on held-out known teams,
  false confident matches on custom teams, damage/speed coverage, unsupported-case
  rate, stale-result exposure, and time needed to inspect/correct a matchup.

Provisional performance budget: under 250 ms p95 from an accepted coherent
snapshot to a rendered cached analysis for the first-release workload. This
excludes upstream observation latency, which must be displayed/measured separately.
Prototype with up to eight moves × two opponents × eight set candidates, batching
and caching equivalent stat/move contexts. Increase coverage based on measurements;
show omitted candidate mass/coverage when truncating. Never block game observation
or UI input on a slow refresh/calculation.

Use reviewed examples and differential/reference tests, not only tests generated
by the same formula implementation. An external simulator is a mechanics reference,
not proof of cartridge accuracy. Prefer small fixtures to committing battle dumps.

## 11. Decisions to revisit at kickoff

Default recommendations are sufficient to begin offline work; these are not
permission blockers for planning:

- Confirm the target regulation and migrated baseline; M-D is now the default.
- Start native PySide6 with a side panel plus compact overlay; verify dependency
  and Windows behavior before investing in elaborate styling.
- Select the calculator based on the compatibility spike; retain the interface
  even if engine choice changes.
- Recheck live provider schemas, access guidance, stat-system meaning and actual
  spread coverage. Never silently follow a provider's default format.
- Ask which parts of the game viewport must remain unobstructed during the first
  UI trial; start with a movable side panel in the meantime.

## 12. Copy/paste prompt for the future task

> Implement the battle helper described in `docs/BATTLE_HELPER_PLAN.md`, beginning
> with M0 and M1. Read AGENTS.md, docs/AGENT_HANDOFF.md,
> docs/DIRECT_READER_HANDOFF.md and docs/architecture_map.md first. Verify that the
> direct-reading migration has reached its agreed completion gate and identify
> the migrated baseline before creating `codex/battle-helper`. Preserve unrelated
> worktree changes; use the PokemonChampBot conda environment. Keep the helper
> passive and reuse the existing observation owner. Inspect the actual migrated
> snapshot contract rather than assuming the APIs from this planning document.
> Build the Champions stat/mechanics compatibility fixtures and a reusable offline
> speed/damage service first, then proceed through the native UI, cached public
> team matching and meta fallback milestones. Distinguish observed facts, published
> candidate stats, metagame assumptions and hypothetical scenarios throughout.
> Do not reuse the heuristic damage/Speed inference as exact calculations. Do not
> enable bot input. Keep this plan and the handoff current with implemented
> milestones, verified commands, validation evidence and remaining limitations.
