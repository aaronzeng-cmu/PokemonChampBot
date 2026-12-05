# Battle helper UI review and refresh plan

Reviewed 2026-09-24 against the current working tree. The implementation notes
below record the subsequent UI changes and their offline validation. Read with `AGENT_HANDOFF.md`,
`BATTLE_HELPER_SINGLES.md`, and `battle_helper_performance.md`; the older UI brief
predates live wiring, Singles, and Mega scenarios.

## Evidence and scope

Reviewed the native PySide6 companion, compact overlay, presentation/controller,
speed line, and reference cards. Rendered the recorded snow spec offscreen at
480 × 860 using the PokemonChampBot environment and the pinned simulator.
No live reader was started and no game input was sent.

Fresh captures:

- [Top of companion](design/screenshots/review_20260924/current_top.png).
- [Damage at bottom of scroll](design/screenshots/review_20260924/current_damage.png).
- [Sets after changing tabs](design/screenshots/review_20260924/current_sets.png).
- [Refresh probe results](design/screenshots/review_20260924/results.json).

The probe changed one presentation field at a time and counted render/discard
calls. Identical and sequence-only presentations skipped subtree rebuilding.
An HP-label-only change discarded **48 widgets**, rendered Damage, Threats and
Sets once each, and invoked `_fit_tabs` **four times**. That change deliberately
kept calculations identical to isolate view behavior; real HP changes may also
need damage/KO updates. One offscreen sample took about 55 ms versus 13 ms for
sequence-only. These are diagnostic samples, not a benchmark or proof of the
user's Windows flashing.

A second probe changed only Frozen state/badge/footer: the companion showed
Frozen while the open compact overlay retained Recorded. This establishes a
chrome propagation defect independently of the reported flashing.

## Recommended visual changes

1. **Give damage more space in the initial viewport.** The current speed card
   occupies about 345 vertical pixels in this capture; actual damage values are
   below the fold. Use adaptive collision lanes and tighter spacing, targeting
   roughly 220–260 pixels for four ordinary active marks where labels permit.
   Expand for crowded ranges, unknowns and Mega alternatives. Do not overlap
   icons to meet a fixed height. At the normal 480 × 860 size, aim to show the
   first attack result without scrolling. Keep hover/pinned stat cards.

2. **Separate team, uncertainty and hypothetical-form meanings.** Currently
   `SpeedLineWidget._sync_buttons` uses dashed outlines for both opponents and
   hypothetical Mega marks, while the Mega help text says dashed icons mean
   hypothetical forms. Keep blue/pink team outlines plus side labels; reserve
   a distinct ghost fill and small `What-if` badge for hypothetical forms.
   Explain the speed asterisk/range briefly. Show a persistent selected-scenario
   chip and a reset-to-observed control when a scenario is active. Preserve the
   existing one-Mega-per-side rule and never present a selection as observed.

3. **Explain the speed-line direction.** The current axis reverses in Trick
   Room (`display_frac`), but both caption constants are empty. Keep the current
   direction behavior initially and add `Earlier within the same priority →`;
   under Trick Room also say `Lower Speed acts earlier`. Keep priority overrides
   and ties explicit. If switching to a fixed numeric axis later, change its
   captions and tests together; do not quietly change the established behavior.

4. **Fix clipped status-move labels.** The damage capture truncates the beginning
   of `Status · 60% accuracy` in each Hypnosis target cell. `_damage_button` uses
   the same large, unwrapped primary label for percentages and status text.
   Separate `Status` from a smaller wrapping `60% accuracy` line; retain large
   numeric damage ranges. Validate long names and descriptions at 420, 480 and
   560 pixels and common Windows scale factors.

5. **Keep Sets compact and make calculation scope easy to scan.** The captured
   Sets page has two short text blocks separated by most of a screen. Top-align
   page contents, put stretch after content, and size each tab from its own
   content. The battle-wide maximum tab/root heights in `_fit_tabs` can preserve
   excess whitespace; do not use one tab's height as every tab's minimum.
   Label damage as `Selected set` and its alternate range as `Across modeled
   sets`; keep population coverage adjacent. Put repeated long explanations
   in Details, while keeping partial coverage and independence visible.

6. **Use a true Singles layout.** `_bind_chips` still binds two board widgets per
   side, assigning the second an empty state when there is one active Pokémon.
   Verify the native Singles view and collapse unused second-slot space based
   on confirmed format, not a temporarily missing Pokémon. Widen the single
   target damage column. A sparse Doubles packet must retain Doubles geometry.

## Likely flash mechanisms, in priority order

- **Confirmed unnecessary widget churn:** `CompanionWindow.apply_presentation`
  has an all-or-nothing board comparison. Once one relevant field changes,
  `_render_damage`, `_render_threats`, `_render_sets`, and `_set_conditions`
  reconstruct their children, including invisible tabs. Destruction and layout
  changes can disturb hover anchors, scroll positions and painting.
- **Confirmed repeated layout work:** `_fit_tabs` runs inside individual render
  methods and again after the body update; even chrome-only updates call it.
  Reused speed icons also receive styles and geometry repeatedly.
- **Plausible transient content oscillation:** `_request_current` can publish a
  retained-analysis/updating frame followed by a completed-analysis frame.
  Its retained call does not pass bundles/hypotheses or Mega presentation
  metadata. Trace whether captions, candidate controls or scenario rows change
  temporarily; do not assume every intermediate frame is visually equivalent.
- **Unconfirmed platform effects:** Qt.Tool reference cards, native overlay flags,
  high-DPI resize and the Windows compositor need on-screen validation only if
  flashes remain after the above. Ordinary refresh does not appear to call
  `setWindowFlags`; avoid blaming it without a trace.

The code already uses short update suppression, scroll pinning, stable speed
buttons, reference-card rebuild guards, and an inflight/latest request gate.
Extend these mechanisms. Adding another broad paint lock or slowing the reader
would miss the demonstrated churn. Qt documents that re-enabling updates
schedules an update; it does not remove layout or child-recreation work.
See [QWidget update controls](https://doc.qt.io/qt-6/qwidget.html#updatesEnabled-prop).

## Implementation sequence for the next agent

### 1. Reproduce and establish a refresh trace

Add an opt-in, bounded diagnostic trace around controller delivery and UI apply:
monotonic time, source generation, battle/epoch, revision, display state, changed
sections, create/delete counts, layout passes, and apply duration. Never dump
whole boards on every poll. Replay representative recorded transitions through
the real controller, including HP changes, switches, stale/recovery, Mega choices,
and Singles/Doubles changes. Record intermediate frames and final frames.

Maintain the existing background reader and UI cadence. Distinguish a whole
window flash, row replacement, tooltip flash and scroll jump in the trace.

### 2. Fix health/chrome propagation first

Give the companion and compact overlay a shared, complete chrome update path.
Propagate Frozen, stale/disconnected, integrity loss, updating and source changes
even when all numeric content is unchanged. Treat `advice_blocked` and display
state as explicit invalidation dependencies; their effects extend beyond badges.
Update the reference host when its health/identity context changes.

Test Frozen → ready and stale/integrity loss → recovery on an otherwise identical
board with both views open. No old advice may appear newly verified merely
because its numbers have not changed. Avoid coupling this fix to the larger
render refactor; it is a small independently reviewable correctness change.

### 3. Replace whole-body rebuilding with section updates

Introduce explicit section signatures for board chips, field conditions, speed,
Mega controls, damage, threats, sets and details. Include every field a section
renders, including provenance, scenario, selection and blocked state. Keep chrome
separate. An HP change may update survival/KO content when their data changes,
but must not reconstruct unrelated Sets or condition widgets.

Keep persistent rows keyed by stable identity: battle/epoch + entity; attacker,
move, target and scenario for damage; defender and threat identity for threats;
candidate ID for sets; side/effect for field conditions. Update labels, values,
visibility and styles only when different. Allocate/remove widgets only when
membership changes; reconnect handlers safely when their associated data changes.
Preserve selected row, focus, hover/pinned reference and scroll anchor when the
same entity survives. Clear these on real identity changes.

Hidden tabs should retain the latest immutable presentation and a dirty flag,
then update before becoming visible. Their data must never lag when opened.
Keep the existing request gate and GUI-thread ownership of widgets. A wholesale
move to QAbstractItemModel/QML is unnecessary for the first fix.

### 4. Stabilize geometry and paint once per delivered frame

After updating all changed sections, schedule at most one pending layout pass
for that UI delivery. Skip fitting when only chrome text changes without a size
change. Compare dimensions before writing geometry or min/max heights. Preserve
scroll by a stable visible-row anchor where possible; clamp when it disappears.

Hold geometry across brief calculating/sparse frames within the same tab, but
release it for deliberate tab/format/battle changes and settled content. Remove
the global ever-growing height coupling. Top-align short pages. Reuse speed
lane assignments and domain while valid; recalculate when necessary for new
ranges or resized windows. Do not reapply identical icon styles or rebind an
unchanged reference card. Keep paint suppression short and synchronous around
the batch; do not span engine work, asynchronous waits or nested processEvents.

### 5. Make intermediate analysis frames coherent

Trace the existing retained-analysis path before changing its behavior. Retain
the last complete calculation envelope, including its set/scenario provenance,
only when its identity and assumptions are still compatible. Show `Updating`
without replacing stable rows with an empty shell. Newly observed board facts
may update promptly, but old computed values must retain their old scope or be
marked unavailable until recomputed. Switches, scenario changes, format changes,
integrity loss and new battle epochs must not inherit misleading old numbers.

If multiple view updates are queued in one event-loop turn, coalesce to the
latest compatible revision. Do not debounce away safety/health transitions or
discard ordered reader events. Keep revision/generation rejection of late worker
results. The visual optimization must not change engine math or reader semantics.

### 6. Validate before calling the flash resolved

Add focused regressions to existing widget/controller tests:

- Identical/sequence-only frames create/delete no content widgets and do not
  trigger unnecessary content layout. HP-only display edits preserve unrelated
  row objects. Actual HP changes still refresh dependent KO/survival displays.
- Frozen/stale/integrity transitions reach both views on unchanged boards.
- Rapid updating → ready transitions preserve selection, scroll and pinned cards
  for surviving entities; switches/new epochs clear invalid references.
- Hidden tabs open with current data. Mega scenarios remain consistent across
  Speed, Damage, Threats and their captions during calculation.
- Status accuracy labels fit; short Sets pages remain top-aligned; Singles uses
  one target column; crowded Speed marks/ties/unknowns remain readable.

Run affected tests in conda `PokemonChampBot`: `test_battle_helper_ui_widgets.py`,
`test_battle_helper_ui_presentation.py`, `test_battle_helper_ui_speed_line.py`,
`test_battle_helper_ui_requests.py`, and controller/analysis, Singles or Mega tests
when those paths change. Use deterministic identity/layout assertions rather
than fragile pixel-perfect screenshots or hard millisecond CI thresholds.

Repeat native captures at minimum/default widths and 100%, 125%, 150% Windows
scaling. Finally replay on the actual Windows Qt backend with companion and
compact overlay open, hover cards pinned/unpinned, then observe a live match
through the passive helper. Correlate a screen recording with the refresh trace.
Offscreen captures cannot validate compositor flashing. Report remaining flashes
by surface and trigger instead of declaring them fixed from screenshots alone.

## Delivery order

Land chrome correctness and the clipped status-label fix first. Then section/row
reuse and layout stabilization, followed by coherent intermediate frames. Apply
the density, legend and Singles refinements with updated native captures.
Preserve the shared lean/standard implementation, passive operation and central
regulation switch. No new engine, reader, bot or packaging architecture is needed
for this work.

## Implementation and validation, 2026-09-24

- Companion and overlay now use the same health/activity badge. Frozen, Updating,
  stale, integrity loss, and recovery reach both on unchanged boards. The overlay
  clears selected damage text during stale/integrity/engine-unavailable states.
- Companion refreshes board, field, Speed, Mega, Damage, Threats, and Sets by
  their own dependencies. Hidden tabs retain the latest frame and render it when
  opened. Field timer labels and same-identity Damage, Threat, and Sets rows
  update in place. Ordinary deliveries fit the active tab at most once; chrome
  updates skip fitting. Speed marks skip unchanged layout/style work and reference
  cards skip unchanged binds.
- Compatible calculating frames retain the complete previous calculation scope,
  including selected set, coverage, Speed, and Mega scenario. A changed active
  matchup, field, battle epoch, format, selected set/scenario, or unhealthy source
  clears that scope until recalculation. Updating remains explicit.
- The refreshed native layout shows a wrapped status accuracy line, explicit
  Speed direction/Trick Room text, visually distinct What-if Mega badges, a
  selected-scenario reset, compact top-aligned Sets, and one-slot Singles board
  geometry. Sparse Doubles continues to show both slots.
- The opt-in trace uses `POKEMON_CHAMP_UI_REFRESH_TRACE=<path>` and writes a
  bounded JSONL file (2,048 events or 2 MiB). It records controller deliveries,
  section changes, created/discarded widgets, layout passes, and apply duration.
  It contains no board or calculation payloads. See
  [after-refresh trace](design/screenshots/review_20260924/refresh_after/trace_final.jsonl)
  and [captures/height metrics](design/screenshots/review_20260924/refresh_after/metrics.json).

Focused regressions: **96 passed** across UI widget, presentation, Speed,
request, analysis, Singles, and Mega tests. In the repeat offline trace, an
HP-label-only update created/discarded **0** widgets and fitted **0** times; a changed
damage value created/discarded **0** widgets and fitted once; chrome-only health
changes created/discarded **0** and fitted **0** times. At 420 and 480 pixels,
the first damage range is visible in the initial viewport for the recorded snow
sample. Its crowded Speed marks require two own-side lanes, so that card is
taller than the ordinary four-mark target.

The Windows compositor flash and 100%/125%/150% display scaling remain to be
checked on screen with the companion and overlay open. Offscreen captures and
widget traces establish the reduced churn, not the absence of a physical flash.
