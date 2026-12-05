# Battle helper UI: implementation brief

**Review 2026-09-24:** See [UI refresh review and implementation follow-up](BATTLE_HELPER_UI_REFRESH_REVIEW.md)
for current native captures, visual improvements, measured widget churn, a
compact-overlay chrome defect, and the staged refresh-flash plan. The historical
milestones below predate current live wiring, Singles and Mega scenarios; consult
`AGENT_HANDOFF.md` for current runtime status.

Prepared 2026-09-14; revised 2026-09-18. The speed-line and Pokémon reference-card revision is implemented in `src/battle_helper/ui/speed_line.py` and `src/battle_helper/ui/pokemon_reference.py`.
Scope: the UI portion of M2/M3, offline first.

**Status 2026-09-18:** Numeric Effective Speed line and Pokémon reference cards
are in the native companion and compact overlay. Ability descriptions export
from the pinned Showdown text tables (`description_schema` 1). Compact overlay
default is 400×400 so stacked speed-line lanes fit; display mode stays
click-through. U5 live wiring is still out of scope.

**Status 2026-09-14:** U0–U4 offline companion is implemented in
`src/battle_helper/ui/`. Launch with `pip install -r requirements-ui.txt` then
`python scripts/run_battle_helper.py --ui --spec tests/fixtures/battle_helper/board_recorded_snow_ninetales.json`.
Native captures: [design/screenshots/](design/screenshots/). U5 live wiring is
still out of scope.

This document supersedes the
provisional UI direction in `BATTLE_HELPER_PLAN.md`; it does not reopen the engine
decision or authorize live-reader promotion.

Open [the visual reference](design/battle_helper_ui_reference.html) alongside this
brief. It contains a companion-panel concept and the two supplied screenshots,
with protected regions. It is a design reference, not a working native application.

## 1. Outcome and design direction

Make three questions answerable in a few seconds:

1. Who acts before whom, under the current conditions?
2. How much does my selected move do to either opponent?
3. What revealed or plausible attack threatens each of my Pokémon?

Use a restrained charcoal/navy surface, a violet selection accent related to the
game's menus, clear side/slot labels, and large aligned damage percentages. Keep
the battlefield visible. Show provenance and coverage close to the claim while
putting the long explanations in a detail drawer.

Deliver two views of the same state:

- **Companion panel:** interactive, resizable, normally beside the emulator. This
  is the complete tool and the first implementation milestone.
- **Compact overlay:** input-transparent, movable in layout mode, with selected
  attack results and the same four-Pokémon speed line. It is optional and
  never the only way to use the helper.

The first release opens a board spec or replay. It must work without an emulator,
network connection, or direct-reader process. Add live connection only after the
existing adapter is validated and the reader's applicable gate is met.

## 2. What the supplied screenshots imply

Both files are 1920 × 1080 emulator-content captures, without desktop window
borders. Their actual repository paths are:

- [frame 141](../logs/direct_reader/20260913_230154_ac4b01d4/frames/000141.png)
- [frame 200](../logs/direct_reader/20260913_230154_ac4b01d4/frames/000200.png)

Frame 141 shows the command screen. The top-right HUD has opposing Milotic at
100% and Ninetales at 85%; the bottom-left has our Milotic 195/202 and Incineroar
179/200. Fight/Pokémon controls occupy the right edge. View Log is on the left;
Snow 4/5 is at the top. The meaning of that timer display must come from reviewed
reader semantics, not be inferred by the UI.

Frame 200 shows Move Info open for Hypnosis: a large panel covers approximately
the left 60%, while the four moves, Move Info/Battle Info and Back fill the right.
Our HP is now 189/202 and 158/200; opposing Ninetales is at 71%, opposing Milotic
has a sleep icon. This is a different board state, not a cosmetic alternate view.

Approximate protected rectangles in normalized content coordinates `(x,y,w,h)`:

- Opponent HUD: `(0.55, 0.00, 0.45, 0.20)`.
- Our HUD: `(0.00, 0.79, 0.46, 0.21)`.
- Right commands/moves: `(0.70, 0.20, 0.30, 0.80)`.
- Weather/status region: `(0.00, 0.00, 0.45, 0.15)`.
- Left log control: `(0.00, 0.27, 0.19, 0.10)`.
- When Move Info is open: `(0.00, 0.15, 0.61, 0.64)` additionally protected.
- Dialogue/subtitle placements vary; do not declare the bottom-center safe from
  these two captures alone.

These are design annotations, not calibrated controller coordinates or a new
screen classifier. There is no universally clear rectangle across the two views.
Default to an external panel. Offer an interior compact position only as an
explicit user placement, and hide it when a known game panel conflicts. Until
reliable panel-state information exists, supply manual hide/show and keep the
external placement as default; do not add OCR just to chase a floating panel.

**Reference-data rule:** the existing `board_recorded_snow_ninetales.json` is
sequence 73, full HP, Snow 5 turns. It is not frame 141 or 200. Show `Recorded
board · seq 73` in that demo. Never combine its damage/HP with a later screenshot
under a live label. Screenshot matching requires separately reviewed specs.

## 3. Layout specification

All dimensions below are device-independent logical pixels. Font scaling and
available screen area take precedence over fixed heights.

### Full companion: default 480 × 860; minimum 420 × 620

Use a vertical layout with a fixed header and independently scrolling main area.
No horizontal scrolling at the default width. At the minimum width, shorten
secondary labels and wrap qualifier text rather than shrinking fonts.

1. **Header, about 48 px:** “Battle helper”; source badge (`Recorded`, `Replay`,
   `Manual`, later `Live`), freeze/resume, overflow menu. Actual format comes from
   the board and is checked against `config.regulation.REGULATION`; the settings
   default derives from `CURRENT_REGULATION`. No independent regulation selector
   or hardcoded current-format paths.
2. **Board context, about 92 px:** two rows, Opponent A/B then Your A/B. Every
   chip has side, slot, species/form and HP as available. This prevents ambiguity
   when both sides have Milotic. An assumed Mega form gets an `Assumed Mega`
   label rather than replacing the observed species silently.
3. **Conditions, about 32–64 px:** compact chips with scope, effect and timer.
   Examples: `Field · Snow · 5 turns (board)` or `Opponent · Screen · ?`.
   A missing condition list means `No conditions reported`, not proof of no effects.
4. **Speed line, about 160–220 px:** all four Pokémon icons on one horizontal
   numeric axis, each with a team-colored outline, side/slot cue, and number or
   range. Nearby icons stack vertically without changing their numeric position.
   This replaces the comparison table. Follow section 3a below.
5. **Main tabs:** `Damage`, `Threats`, `Sets`. Default is Damage. Do not show
   disabled What-if/Bot tabs as permanent clutter in this release.
6. **Details drawer:** opened by a damage cell, speed relation or assumption link.
   It expands below the main content or into a wider inspector when space permits.
7. **Footer, about 30 px:** source position/health; `Assumptions (n)`; source menu.
   Timing/hash/debug details belong behind a Diagnostics action.

### Damage tab

- Our A/B attacker selector, with explicit species labels; switching it does not
  recalculate unchanged analysis. Initial selection is our A. Do not infer the
  selected game actor from green pixels; following a game-selected actor is a
  later capability requiring validated ownership evidence.
- Four move rows in stable input order; two target columns in opponent A/B order.
  Maintain the order across updates. Do not sort by raw damage or call the maximum
  “best move.” The existing `best_outgoing()` uses absolute HP and is not a tactical
  recommendation or an appropriate cross-target ranking.
- Each damage cell shows its selected-candidate percent range in 17–18 px tabular
  numerals, with the across-candidate envelope underneath only when different.
  Selected-candidate mode must say which candidate is selected.
- KO odds may appear on a second line only with their condition and coverage;
  use a compact shared caption for identical scope across an entire row. Different
  scopes require cell-specific labels. Never hide all qualifiers in a tooltip.
- A narrow range mark/HP marker may supplement the numbers. Use a consistent
  0–100% visual scale, cap the drawn shape at 100%, and keep actual over-100%
  numbers visible. Do not compare raw HP bars across defenders with different HP.
- Status moves say `Status` with useful existing feasibility details; do not show
  `0 damage`. Self-target moves get one full-width neutral row instead of two fake
  opponent targets. If target scope is unavailable, withhold applicability instead
  of inventing it from the duplicated text-renderer cells.
- Spread attacks get a `Both opponents` label. Clicking a row is inspection, not
  selecting a game move or proposing a joint turn. Show ally-hit notes if supplied.
- Critical-hit rolls remain in the drawer when present; they are not the default.

### Threats tab

- Select which of our Pokémon to inspect. Its HP and survival scope remain visible.
- Sections `Revealed` then `Possible`, with compact attacker/move rows and damage.
  Possible attacks identify Public set or Metagame. Sort within a section by
  maximum modeled percentage against that selected defender, retaining selection
  by stable IDs when results update.
- Use “Survives modeled single hits” or “KO possible from …”; keep selected-set
  versus population scope explicit. A model-based survival result is not `Safe`.
- The core contains a rough focused-pair summary; do not style it as a completed
  M4 action-pair simulator. Keep it in details with the existing assumptions until
  its sequential/intermediate-effect semantics are validated.
- Empty Revealed means `No opposing attacks revealed in this board`, not no threats.

### Sets tab and detail drawer

- Show source mode first: Published team, In-game spreads, Meta fallback, or
  Observed only. Distinguish a six-member roster hypothesis from the selected
  joint calculation bundle. Current metagame data is from championsbattledata.com;
  Pikalytics is not the source of these Champions spread frequencies.
- Show candidate roster name/source, match category, known/missing stats and a few
  match reasons. Do not show a fabricated match-confidence percentage.
- Expose actual calculation bundles with their A/B member spreads and assumptions.
  `Use for displayed ranges` chooses a bundle; it must not collapse the whole
  population or imply that the selected set is confirmed.
- Missing/publicly unpublished stats, nature pairing, independent-slot modeling,
  dataset age and omitted alternatives stay inspectable.
- “Pin” currently reorders hypotheses; it does not necessarily force a different
  bundle/source strategy. Defer pin/reject buttons until their end-to-end semantics
  are explicit and tested. Do not wire a polished control to a no-op state field.
- A selected result's drawer contains: actor/target, selected candidate, damage
  rolls, target HP interval, ensemble envelope, KO basis/coverage, feasibility,
  source links, assumptions, unsupported mechanics. Provide Copy calculation.
- Source links are user-initiated. No refresh/fetch on hover or in painting code.

### Compact overlay: approximately 400 × 400

The 2026-09-18 speed line needs more height than the original 384 × 220 sketch.

Keep only source/age or replay index; the four-Pokémon speed line;
selected attacker + inspected move; both target ranges; a short scope line; and
current conditions. If no move is inspected, say `Select a move in companion`.
Do not auto-fill the maximum damage move as advice.

The overlay is a second view, not a second calculator. No tabs, scrollbars or
hover-only information in input-transparent mode. Enter layout mode from the
companion to drag it and choose external/interior placement; exit layout mode
restores click-through. Persist compact and full-panel placement separately.

## 3a. Speed line and Pokémon reference cards — 2026-09-18 revision

Implement this as an incremental change to the existing native companion. Do
not restart U0–U4 or rewrite the engine. The earlier speed matrix is superseded
in both the companion and compact views.

### Numeric line with Pokémon icons

- One horizontal axis labeled **Effective Speed**, increasing left to right,
  with Slower/Faster end labels and readable ticks. All four active Pokémon
  share the same scale. Our team uses a blue solid outline; opponents use a pink
  dashed outline. Include A/B badges and accessible side/species names so neither
  team nor identity depends only on color.
- Use form-aware local assets from `src/cv_bridge/assets/pokemon_icons/` (Milotic,
  Incineroar and Alolan Ninetales already exist). About 32 px icons inside 40 px
  focusable targets. Use a named fallback when an icon is missing; never silently
  use the wrong form. No fetching during hover or painting.
- Exact Speed gets a dot at its numeric coordinate, an icon connected to it by
  a short leader, and its number beside the icon. An exact number inferred from
  a set remains labeled **Assumed**.
- A Speed interval gets a capped segment from low to high with its range label,
  such as **101–115**. Anchor the icon at the interval center only for layout;
  omit a midpoint dot and never suggest that center is a predicted value or that
  the interval is a uniform probability distribution.
- Handle collisions with stable lanes above/below the line. Move labels/icons
  vertically, preserving x coordinates and leader anchors. Exact ties share x;
  intervals really overlap. Do not space Pokémon evenly like a categorical list.
- Reference board: our Incineroar 96, our Milotic 103, opposing Milotic 101–115,
  opposing Ninetales 177. Our 103 lies inside the opposing Milotic range. That
  uncertainty should be obvious without reading a table.
- Derive a padded numeric domain from visible bounds; keep it stable for the
  board/epoch when possible, expand for outliers, reset on battle change. Handle
  all-equal values with a nonzero domain. Unknown Speed goes in an **Unknown**
  group outside the numeric axis, never at zero. Measure labels at actual DPI;
  allow extra vertical lanes rather than shrinking text or clipping ranges.
- Mirror the numeric axis under Trick Room so slower Pokémon sit on the right,
  where faster Pokémon sit otherwise. Priority and other order-changing effects
  remain qualifications and do not move x.
- Hover/focus highlights the entity's marker or interval. Existing cross-side
  verdicts may appear in inspection, but the matrix is not the primary view.
  The compact overlay uses this same component/data with tighter spacing; its
  previous approximate height may grow to fit icons and labels.

### Reference card on Pokémon hover

Provide one reusable reference card on Pokémon icons/names in the speed line,
board context, and attacker/target labels. Key it by entity ID and displayed form,
not species text: two Milotic must show the correct team's information.

1. Icon, species/form, and **Your/Opponent · A/B**.
2. **Ability:** current known name, concise effect description and provenance.
   If only the selected candidate supplies it, label **Assumed**. If unknown,
   state that explicitly; species-legal alternatives may be listed as possibilities
   but must not appear as the confirmed active ability. Distinguish current
   changed/suppressed ability from the species' ordinary ability when known.
3. **Base stats:** numeric HP, Atk, Def, SpA, SpD, Spe in that fixed order, using
   a compact 3 × 2 grid. These are species/form base stats, not trained stats,
   stat points, boosted values or the effective Speed plotted above.
4. Optional separate **Effective Speed** row with current modifiers and assumptions.
   Label assumed Mega stats explicitly and retain the observed form identity;
   do not silently present assumed Mega reference data as observed current data.

Open after about 200 ms hover or immediately on keyboard focus. Moving into the
card keeps it open; use a short exit delay. Click/Enter pins it; Escape or outside
click dismisses it. Hover does not steal focus. Constrain its 280–320 px width to
the screen, flip placement near edges and wrap descriptions. Rebind atomically
on presentation changes, or close it if its entity/form disappears after a switch.

The compact overlay cannot receive hover while click-through. Reference cards
work there only in explicit interaction/layout mode; otherwise use the companion.
Never add invisible input capture or silently disable click-through for tooltips.

### Data plumbing and implementation order

The existing `ChampionsDex.base_stats()` and `ability()` provide local reference
lookups. Inspection on 2026-09-18 found empty `short_desc` for sampled abilities;
include compatible versioned description enrichment/export in this change. Prefer
Champions-reviewed descriptions from the pinned local data. If unavailable, show
**Description unavailable** rather than inventing effects or borrowing incompatible
mechanics. Cache icons and text; no network, engine calls or damage recalculation
on hover.

Add immutable per-entity `PokemonReference` data to the existing presentation:
observed/displayed/assumed form, local icon key, current or candidate ability with
provenance/description, possible abilities if unknown, six base stats, and dex/
description version. Populate on the worker from the same snapshot/bundles as
analysis. Species data can be cached by dex-version/form; current abilities and
provenance remain per-entity. Reuse SpeedProfile bounds/modifiers for plotting.

Suggested new components: `ui/speed_line.py` for numeric geometry, collision lanes
and icon interaction; `ui/pokemon_reference.py` for the reusable card. Preserve
existing architecture and adapt names if equivalent components already exist.

Implement reference-data enrichment first, then the full-panel speed line/card,
then reuse them in the compact view. Add focused geometry and interaction tests
listed in section 11; capture native screenshots of overlaps, Trick Room, hover
cards, unknown values and narrow/high-DPI layouts. Update the implementation
status only after this revision is delivered; the HTML is a design reference.

## 4. Visual system and accessibility

Use Qt Widgets with custom delegates for dense numeric cells; reserve custom
painting for simple range marks and the shared speed line. Avoid a web view,
glass blur, perspective/skewed text, animated backgrounds or copying the game's
bright gradient buttons. The companion should be quieter than the battlefield.

Suggested initial dark-theme tokens (centralize in `ui/theme.py`):

- Window `#101521`; panel `#192131`; raised/selected-neutral `#222D40`.
- Text `#F1F5FB`; secondary `#B8C4D8`; separators `#354258`.
- Selection/focus `#B6A5FF`; own side `#91C9FF`; opponent `#F3AEC8`.
- Caution `#F2CA82`; favorable `#91DEB6`; unavailable uses secondary text plus label.

Use Segoe UI Variable when available, then Segoe UI/system sans. Body and table
labels 14 px, metadata 12–13 px, section labels 13 px medium, primary numbers
18 px semibold, title 19 px. Use tabular figures for HP, damage and speed. Minimum
click targets 32 px; normal buttons 36 px. Spacing follows 4/8/12/16 px; outer
padding 16 px; corner radius 8 px. Use one-pixel structural borders and no shadows
inside dense lists. Let the native frame handle window resize and accessibility.

Color is never the only distinction. Use words and side/slot labels in addition
to hue. Selected cells have a visible border/focus indicator. Ensure normal text
contrast at least 4.5:1 against its actual background; test tokens in selected and
disabled states. Keyboard navigation, focus order and screen-reader cell labels
must identify side, slot, move, target and scope. Do not shrink below 12 px to fit.

Pokémon icons are required on the speed line, with named fallbacks if missing.
Other icons/sprites remain optional accents with local caching and text fallback. Start
with native line icons or existing local assets; no network dependency or new
illustrations are needed. Long forms such as “Ninetales (Alola)” wrap or have a
full accessible name, never lose the form distinction silently.

## 5. Honest labels are part of the design

Use these presentation mappings consistently:

- Observed -> `Observed`; own profile -> `Your team`; manual -> `Entered`;
  published candidate -> `Public set`; meta assumption -> `Meta assumption`;
  default -> `Unverified default`; scenario -> `What-if` (later).
- Numerically exact Speed from a meta set remains `Meta assumption`. The current
  `SpeedProfile.is_exact` only describes whether the number is an interval.
- Partial weighted KO: `24% KO if it connects · modeled spread pairs cover 5.2%`.
  Detail: conditional on modeled sets; independent opposing spreads; no guarantee
  about unlisted sets. Actual values come from the current result, not this example.
- Unweighted candidates: `KO possible in modeled sets`, not invented odds.
- `None` means `Unknown`/`Unavailable`; zero is a real value, not missing.
- Possible Protect is different from active Protect. Raw move accuracy may differ
  from effective hit chance under conditions; never multiply damage by raw accuracy
  or label it effective hit chance without an engine-supported contract.
- Inferred timers carry `Estimated`; unknown timers `?`; supplied board timers
  carry `Board`. Do not decrement field timers using a GUI wall clock.

Important measurement from this planning session: running the supplied spec with
the current core used **four joint bundles covering approximately 5.2% of modeled
spread-pair population**, although the overall cache's per-species top-ten average
is around 46%. UI coverage must describe the actual calculation scope. Do not put
“46% coverage” on every battle or borrow a marginal percentage for a joint result.

Also preserve the Mega assumption explicitly. The provider's usage threshold is
a candidate-selection heuristic; a 95%-used stone is not proof that Mega evolution
has already happened in the current board. Display “Assumed Mega …” where relevant.

## 6. Small contract additions before UI polish

Reuse `AnalysisSnapshot` and the underlying source/board contracts. Do not parse
`render_analysis()` strings into widgets. The current model supports the main
panels but does not yet carry all board context and candidate controls structurally.

Introduce an immutable UI delivery envelope, for example `HelperPresentation`:

- source kind/label, `SourceHealth`, replay position/count, explicit UI mode;
- board context: session/battle/epoch, turn with provenance, format, active chips
  with entity ID/side/slot/form/HP/provenance, and scoped condition metadata;
- the existing `AnalysisSnapshot` and its input identity/fingerprint;
- structured calculation bundle summaries, selected bundle ID, population coverage
  unit/basis, source date, modeling assumptions and request revision.

Build it alongside analysis on the worker, from the **same** `SpecSnapshot` and
resolved bundles. Widgets receive no engine reference and never read mutable
tracker internals. Do not reconstruct bundle metadata by splitting assumption
strings. The result's candidate ID may represent a joint bundle: verify the
actual mapping before implementing selectors.

Extend a few result fields additively if needed: target scope, structured coverage
unit (species vs joint pairs), condition provenance and effective-accuracy status.
Keep defaults/backward compatibility for CLI/tests. This is presentation metadata,
not a new inference engine. Display unknown values honestly if they are unavailable.

## 7. Controller and worker design

Suggested files:

```text
src/battle_helper/ui/
  app.py                 # QApplication entry and optional dependency handling
  theme.py               # tokens and central styles
  presentation.py        # envelope, pure formatting, labels, stable view IDs
  controller.py          # source, request revision, selection, mode lifecycle
  worker.py              # sole owner of service + warm engine on worker thread
  main_window.py         # companion, tabs, menus, details
  models.py              # QAbstractTableModel/list models
  delegates.py           # damage/range/coverage painting
  overlay.py             # compact input-transparent view
  window_anchor.py       # Windows attachment, DPI conversion, geometry persistence
tests/test_battle_helper_ui_*.py
requirements-ui.txt
```

Add `--ui` and optional `--compact` to `scripts/run_battle_helper.py`, preserving
the existing text/JSON modes. Import PySide6 only on the UI path. Reject incompatible
CLI combinations clearly. Resolve paths from repository configuration, not CWD
assumptions. Freeze the tested PySide6 version in the UI extra; install it in the
existing PokemonChampBot environment when implementation starts.

Create a worker QObject on QThread, with queued request/result signals. The worker
constructs, uses and closes the existing `BattleHelperService` and warm Node engine
on one thread. Main-thread UI code does not mutate `HelperState` concurrently.
Use Qt's documented [worker-object pattern](https://doc.qt.io/qtforpython-6/PySide6/QtCore/QThread.html).

Allow one calculation in flight and one replaceable pending request. Coalesce
replay scrubs and source updates; discard late results using source generation,
session/battle/epoch, sequence, fingerprint **and UI request revision**. A candidate
change at the same sequence is still a new request. Prefer ignoring obsolete work
over terminating a thread. Close should stop intake and clean up the owned engine
within its existing timeout policy, without leaving processes behind.

Atomically swap the whole presentation. Keep attacker/move/tab/scroll selection
by stable IDs within a battle; clear invalid selections after switches. Clear
candidate selection on a new battle/source unless the user explicitly reloads it.
The same-spec replay stepping API already exists; use it rather than decoding
game capture JSONL in widgets. `--replay` currently means a sequence of specs,
not a raw direct-reader journal.

## 8. Mode and failure behavior

- **No source:** Open board/Open replay, plus a deliberate Load example action.
  Do not boot into invented live data or auto-connect to the emulator.
- **Recorded/manual:** explicit badge, stable board values, no meaningless live
  age countdown and no time-based expiry of an archived board.
- **Replay:** entry index/count, Previous/Next, slider, optional Play/Pause with
  user-selected pacing. No claim of original timing if the specs lack timestamps.
- **Calculating:** retain prior results only under `Previous board · updating`;
  if identity changed, clear affected cells instead. Show subtle progress, not a
  full-screen spinner on every update.
- **Live** (later): source age and health. Local receive monotonic time governs
  freshness unless producer clock alignment is guaranteed; never subtract saved
  timestamps from a different process/session clock and call that live latency.
- **Frozen:** freeze the displayed presentation, continue monitoring source health
  separately, and show `Frozen` prominently. Resume requests the latest board.
  Do not label offline replay pause as a connection failure.
- **Stale/disconnected/integrity lost:** remove “current” language immediately;
  affected results unavailable or visibly retained as history. Integrity failure
  stays blocked until the source's defined recovery/reset, not a UI button that
  flips authority flags. No stale candidate survives a new battle unnoticed.
- **Engine unavailable:** show the actual recovery action (retry/load dependency)
  and retain supported board context. No fabricated damage fallback.
- **Unsupported calculation:** affected cell says `Unavailable · reason`; other
  valid cells still work. Empty threats do not imply survival.

The future live source remains an adapter behind the same controller. It must
not start a second reader, import the executor, or require live control authority
merely to show an approved passive snapshot.

## 9. Native placement, focus and shortcuts

Anchor to the selected emulator's content rectangle, not a hardcoded title or
desktop coordinate. Offer a window picker; remember the selection only while
its process/window identity remains valid. Never move/resize the emulator without
an explicit user action. If side space is insufficient, detach the companion or
offer compact mode rather than covering the controls automatically.

Use frameless/topmost/input-transparent behavior for the compact window, with
explicit layout mode to accept input. Keep its painting surface nearly opaque for
legibility; transparency is for unused window area, not faint text. Qt's relevant
[window flags](https://doc.qt.io/qtforpython-6/PySide6/QtCore/Qt.html) support this
direction, but Windows focus/click behavior requires manual testing.

When an attached emulator is minimized or no longer foreground, hide the compact
overlay by default. The companion may remain visible for inspection. A detached
companion uses normal window behavior; always-on-top is opt-in. Do not repeatedly
raise/activate windows on every frame.

Qt uses logical coordinates; native Windows APIs may expose different units.
Centralize conversions, handle negative monitor origins, recompute on DPI/screen
changes and clamp restored geometry to available screen space. Test at 100%, 125%
and 150%, including cross-monitor movement. See [Qt high-DPI guidance](https://doc.qt.io/qt-6/highdpi.html).

Shortcuts while companion-focused: Ctrl+O open board, Space freeze/resume (unless
editing a control), Escape close details. Optional configurable system shortcuts
for hide/show and freeze should use normal hotkey registration, report conflicts,
and unregister on exit. No keyboard hooks, game input synthesis or game-key remaps.
With no global shortcut available, native taskbar/companion controls must suffice.

## 10. Ordered implementation milestones

### U0 — Freeze the interface contract and fixtures

Inspect current APIs/status (other work is ongoing), capture the existing CLI
baseline, and add the minimal presentation fields described above. Reuse the snow
spec and three-turn replay. Add explicit synthetic presentation cases for stale,
no source, engine failure, speed tie/overlap, long names, partial coverage, assumed
Mega and missing target identity. Label synthetic cases; do not pass them off as
reviewed game mechanics.

Done: every visible field has a typed source, and the UI can be implemented without
string-parsing reports or waiting for a live feed.

### U1 — Native companion, Damage tab and speed panel

Add optional PySide6 dependency, launcher, theme, worker/controller, board header,
conditions, four-Pokémon speed line, damage grid and basic cell details.
Deliver real calculation results with the recorded badge. Preserve the CLI.

Done: the snow spec is readable at 480 px width, attacker switching works, status
moves do not look like zero damage, scope remains beside KO claims, and the UI
stays responsive during analysis. Capture native screenshots, not only HTML mockups.

### U2 — Threats, Sets, details and replay

Add threat grouping, survival scope, actual bundle selection, source explanations,
coverage, inspector, copy calculation, replay controls and freeze. Defer factual
board editing/what-if mutation: Open/reload edited spec is sufficient for this
release. Corrections dataclasses existing in core do not mean an editing workflow
is already implemented.

Done: a selected joint bundle updates all relevant panels coherently, rapid replay
scrubbing cannot paint old results, and possible attacks are never shown as seen.

### U3 — Compact overlay and Windows attachment

Implement the second view and placement controls; follow the same presentation
and user selection as the companion. Exercise window moves/DPI/minimize/hotkeys.
Use both supplied captures to check protected regions and large-panel conflicts.

Done: clicking through the overlay reaches the underlying app in display mode;
layout mode visibly captures input; no game control is obscured by the default
placement; external panel works if attachment fails.

### U4 — UI acceptance and launch handoff

Run focused headless/UI tests and manual Windows checks. Add UI smoke fixtures,
native screenshots for normal/compact/stale/details views, verified setup/launch
commands and a supported-state checklist. Re-measure actual warm analysis latency;
do not promise rendering below 250 ms when the engine exceeds the budget.

Done: offline UI is usable independently of reader readiness. Update status to
say UI complete/offline; do not claim live tested or M4/M5/M6 complete.

### U5 — Separate live integration gate

Journal replay and live follow are wired through `direct_ingress` /
`helper_packet`. Authority stays false; the helper never taps. Remaining U5
acceptance is a live 1.2.1/3796 session (initial pair, one switch, one target
screen) plus overlay DPI/click-through on Windows. This is not authorization
to promote reader fields or invent opponent Pokémon.

## 11. Verification and acceptance checklist

Use meaningful UI behavior tests, not one test per label. PySide6/pytest-qt tests
can be optional in the base environment but must actually execute in the UI
validation environment. Report skips; the previous 160 passing core tests are a
reported baseline, not a claim that they were all rerun for this planning task.

- Same-named Milotic on both sides stays unambiguous in grid, inspector and clipboard.
- All four Pokémon appear on the speed line. Ties share x, overlapping ranges
  retain uncertainty, and collision lanes preserve numeric coordinates. Test
  all-equal values, unknown Speed, wide ranges and 420 px width / 150% DPI.
- Trick Room mirrors the numeric axis so slower Pokémon sit on the right.
  Priority never changes plotted Speed. Pairwise inspection remains consistent.
- Reference cards show the correct entity/form, ability provenance and effect,
  and all six base stats. Test same species on both sides, assumed Mega, changed
  or unknown ability, missing assets/descriptions, keyboard pin/dismiss, screen
  edges and switching while open. No engine/network work on hover.
- Compact display mode remains click-through; reference cards there require
  explicit interaction mode. Verify native Windows pointer/focus behavior.
- Damage grid preserves selected-candidate vs envelope vs KO-population scope.
  The actual modeled coverage appears, including low single-digit joint coverage.
- Status/immune/unsupported/missing are distinct from numeric zero.
- Meta exact-number Speed and assumed Mega remain tagged as assumptions.
- Candidate changes and replay seeks reject obsolete results at identical sequence
  numbers via request revision; all panels swap atomically.
- Freeze, source loss, epoch reset and resume never repaint stale data as live.
- A static spec is not falsely disconnected because its capture age is unknown.
- Tab order, keyboard activation, screen-reader labels, text scaling, long form
  names and contrast are usable at 420 px minimum width.
- Native screenshots checked at default size, minimum size, 125/150% DPI, and with
  Move Info open in the game; focus/click-through checked manually on Windows.
- CLI text/JSON modes still work without PySide6. Closing cleans up only owned
  UI/worker resources, with no new game input or changes to the direct reader.

Suggested future commands after implementing the flags (not available yet):

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pip install -r requirements-ui.txt
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/run_battle_helper.py --ui --spec tests/fixtures/battle_helper/board_recorded_snow_ninetales.json
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/run_battle_helper.py --ui --replay tests/fixtures/battle_helper/replay_three_turns.jsonl
```

## 12. Prompt for the implementing agent

### Current follow-up — speed line and reference cards

> Apply the 2026-09-18 revision in section 3a to the existing native UI. Replace
> both speed tables with a shared numeric speed line carrying Pokémon icons,
> team outlines, side/slot labels, exact values or ranges, and collision-aware
> lanes. Preserve ties, overlaps, unknowns and Trick Room/priority semantics.
> Add hover/focus/click reference cards with ability name/effect/provenance and
> six form-specific base stats. Enrich missing descriptions from compatible local
> sources and retain honest fallbacks. No engine/network work on hover; keep the
> compact view click-through outside explicit interaction mode. Read current
> AGENTS.md and handoffs, use the central regulation configuration, preserve
> unrelated changes and existing engine/live gates. Run focused tests and capture
> native screenshots. This is an incremental UI change, not a U0–U4 rebuild.

### Original implementation brief (historical)

> Implement U0–U4 in docs/BATTLE_HELPER_UI_PLAN.md. Read AGENTS.md,
> docs/AGENT_HANDOFF.md, docs/architecture_map.md and section 0 of
> docs/BATTLE_HELPER_PLAN.md first. Inspect docs/design/battle_helper_ui_reference.html
> and both linked screenshots for layout constraints. Keep the existing pinned
> Showdown Champions engine and offline service; this is a native PySide6 UI task,
> not an engine rewrite. Use PokemonChampBot Python 3.11 and optional UI dependencies.
> Derive regulation labels/defaults/paths from config/regulation.py, and distinguish
> recorded board format from the current configured format. Build a 480 px companion
> with board context, conditions, the speed line and Pokémon reference cards, Damage,
> Threats, Sets and detail inspection, then a compact input-transparent overlay.
> Deliver typed presentation metadata where the existing result lacks it; do not
> parse text reports. Use real offline specs/replays first. Preserve candidate
> scope, actual joint coverage, observed-versus-assumed identity, and explicit
> recorded/frozen/stale modes. Keep service/engine work off the GUI thread and reject
> outdated results by source identity plus request revision. Do not build M4
> inference/what-if mutation, promote reader authority, attach a second reader,
> send game input or start a bot. Preserve unrelated worktree changes. Verify the
> actual native layout and interaction behavior, run focused tests with skips
> reported, and leave verified launch commands/screenshots/status in the handoff.
