# Battle helper evidence and state-capture audit

Updated 2026-09-19. This audit covers the passive direct-journal → helper-packet →
`BattleSnapshot` pipeline. It does not authorize memory writes, taps, or automated
control. `state_authority`, `command_ready`, and `taps_enabled` remain false.

## Decision rule

Every field belongs in one of three lanes:

1. **Promoted memory evidence** — past recordings and reviewed fixtures establish
   ownership, freshness, lifecycle, and meaning. The helper may use the value when
   the field-specific contract passes; otherwise it stays unknown.
2. **Memory candidate** — a plausible path exists, but ownership, meaning,
   completeness, current-build behavior, or transition handling is not yet strong
   enough. Capture it as evidence and fail closed until promoted.
3. **Text/public evidence** — the value is hidden from the local player's memory,
   a required native back-reference does not exist, or the reviewed UI path is
   empty. Use native subtitle/popup/Battle Info text or the standardized battle
   transcript when public; otherwise keep it unknown or represent it as a meta
   hypothesis.

A captured subtitle is reliable evidence for the text it contains, but the sampled
subtitle stream is not a complete event feed. Absence of a line never proves that
an event did not happen.

## 1. Reliably captured from reviewed evidence

These are reliable only inside their stated gates; no field is allowed to bypass a
stale, ambiguous, incomplete, or integrity-lost packet.

### Feed and lifecycle

- Build/hash and schema compatibility, monotonic sequence/source time, lifecycle
  epoch, clean shutdown versus integrity loss, reader freshness, and world-root
  availability.
- Owned-root arbitration and invalidation, including moved owned pointers and
  scene/root replacement. Missing or conflicting roots fail closed.
- Packet freshness and late-result rejection in the helper worker.

### Player-owned current state

- Six-member player roster identity through the complete `GroupIndex` fingerprint.
- Exact current HP/max HP and fainting for proven player-owned Pokémon.
- Player active A/B when either the reviewed target-owner join or the complete
  world-position contract succeeds. World indices 1/2 agreed with 171/171 reviewed
  target overlaps; a short current-build lead/switch/target recording is still a
  desirable validation, not a reason to weaken the contract. The helper may retain
  the last complete pair for display, but every calculation now requires the pair
  to be complete in the current observation; incomplete switch/root snapshots set
  `world_pending` and fail closed.
- Native status codes 0–6: none, paralysis, freeze, burn, regular poison, toxic,
  and sleep, including the reviewed sleep cure back to none.
- All seven bounded battle stages in `[-6, 6]` when the complete stage row is
  present.
- Native Mega state and reviewed current-type/form transitions as typed evidence.
- Four move names, slots, and PP when the exact owned `PokemonData` join is present.
  Missing/conflicting text variants are withheld.
- Reviewed owned ability/item MdIds and visible Team Screen labels under exact
  owner/visibility joins. Item id 0 is a reviewed empty/consumed item.

### Field and legality evidence

- Reviewed native field names: sun, sandstorm, Grassy Terrain, Tailwind, and Light
  Screen. When a world `EffectData` row supplies valid lifespan/elapsed values,
  remaining turns are `max(1, lifespan - elapsed)` while the row is active.
- Same-occupant faint negatives, zero-PP negatives, Choice-lock rejection, and the
  four reviewed switch error semantics. These are packet-local negative facts,
  never a complete positive legality mask.
- Ordered history row completeness when the native list contract passes. History is
  historical evidence only and never overwrites current state.

### Opponent public state

- A captured native send-out, withdraw, faint, or Mega subtitle can update opponent
  A/B through the conservative text reducer. A two-lead send-out establishes A then
  B; a single replacement requires one uniquely vacant/pending slot.
- Enemy HUD displayed HP percentage and faint marker when uniquely joined by public
  species name. This is not exact opponent HP/max HP.
- Visible Battle Info species/type/ability/item labels when uniquely joined by
  public name and current visibility checks.
- Captured move, status, stat-stage, field, side-condition, restriction, and
  ability/item text as individual public observations.
- An unqualified public `Indeedee` label is explicitly form-ambiguous. It carries
  both `indeedee` and `indeedeef` into the meta posterior, where each candidate
  uses its own base stats and published spreads. Because the cache has no
  male-versus-female usage prior, form-weighted KO probabilities are withheld.
  Female-only Follow Me or Own Tempo resolves female, while Inner Focus resolves
  male; shared Psychic Surge/Synchronize evidence cannot resolve either form.
  Session `20260920_184337_71678d3d` is the first live promotion fixture:
  sequence 5159 says “The opposing Indeedee used Follow Me!” after the same
  Pokémon withdrew from A and re-entered in B. Journal replay resolves slot B to
  `indeedeef`, removes the two-form candidate set, preserves the public label
  `Indeedee`, and sends only female base stats/spreads to the meta-build pipeline.
  A later independent battle in session `20260921_233109_73fdea04` repeats the
  result: sequence 4844 records Follow Me and journal replay resolves slot B to
  exact `indeedeef`. In contrast, session `20260921_221858_18196e89` exposes
  only shared Psychic Surge; replay deliberately retains both form candidates.
  This positive/negative pair confirms that public evidence constrains the meta
  posterior without guessing from a shared ability.
- Explicit item-loss/consumption text clears the current item and records an
  `item_absent` transition. Stale Battle Info or clone joins cannot refill it.

## 2. Memory candidates that need more work

### Highest value

- **Battle-history public form/gender identity.** History content is the remaining
  trustworthy native candidate (`_pokeNo`, `_form`,
  `_gender`, `_isShiny`, `_playerSide`). Earlier captures did not follow the
  persistent `HistoryContainer` root. Sessions
  `20260921_221858_18196e89` and `20260921_233109_73fdea04` identify its
  `_historyData` target consistently as
  `System.Collections.Generic.Dictionary`2` (708 and 3,004 observations), while
  the visible fallback list stayed empty because Battle History was not opened.
  The dictionary's bounded bookkeeping fields and entries-array reference are
  now allowlisted for the next recording. Entry values remain opaque: their
  generic value type and inline stride have not been established, so no numeric
  form/gender code is promoted. Compact observations retain dictionary
  count/free-count and entries runtime type/opacity. The helper
  joins a history subject to a current opponent only when
  its National Dex number matches exactly one text-tracked slot; keep it as
  corroboration rather than the primary source.
- **Current-build A/B continuity.** Record one short 1.2.1/3796 match containing
  leads, one ordinary switch, and one target screen. Require two coherent world
  observations, exact owned-object joins, target agreement, and invalidation across
  switch/root transitions. Measure misses and false assignments; do not loosen the
  existing gate.
  The software-side transition gate is implemented: stale A/B remains display-only
  while the current world join is absent or incomplete. The live recording and
  measured miss/false-assignment report remain outstanding.
- **Broader native field/side IDs.** Continue opportunistic joins from
  `native_ids.jsonl` and `unnamed_volatiles.jsonl`. Promote an MdId only after a
  unique screen/subtitle/world correlation and a replay fixture. Unknown IDs must
  keep the affected calculation blocked.
- **Player volatile semantics.** MdIds 49/56/66/5/15 have owners but not unique
  names. Add a temporal correlation report against parsed Protect, Taunt, Encore,
  Disable, Substitute, and start/end lines; require negative examples before
  promotion. Zero lifespan/elapsed remains presence-only.
- **Ability/item transition semantics.** Text acquire/loss/consumption and Trace
  replacement now have positive transition fixtures, including protection against
  stale item refill. Extend the reviewed native mapping table and cover other
  ability replacement/Mega transitions before promoting broader semantics. A name
  seen once is not a permanent held item or active ability.
- **Native turn anchoring.** Carry `WorldData.GameElapsedTurns` with every parsed
  action-order observation and reject cross-turn pairs. This is now enforced for
  the speed posterior; add replay coverage from a real multi-turn capture.

### Lower priority / separate milestone

- Independent selected-panel ownership when the existing native reference is null.
- Complete positive move, target, switch, and Mega legality; actor/turn readiness;
  command acknowledgement. These belong to Milestone B. Widget interactability and
  `TargetIndex` are not substitutes.
- Remaining switch error codes/timings and other individual target scopes.
- Additional current-form/type transitions beyond the reviewed Mega cases.

### Promotion checklist

For each field: identify a typed owner; prove current visibility; define TTL and
reset behavior; cover switch/faint/form/scene transitions; add unavailable,
ambiguous, stale, and contradictory fixtures; then add it to the narrow policy.
Until every item passes, keep the field evidence-only.

## 3. Not reliably readable from memory; use text/public sources

### Opponent hidden internals

Opponent `PokemonData` is intentionally opaque because it is not proven
player-owned. Do not read or infer from memory:

- exact opponent stats, stat points, IV-like values, or max HP;
- unrevealed moves, held item, or ability;
- opponent bench internals or a private persistent battle-slot pointer.

Use public team sheets and in-game usage spreads as hypotheses. Constrain those
hypotheses with observed public action order, damage, HP%, revealed moves,
activations, and form changes. Hidden alternatives remain explicitly unmodelled.

### Closed native paths

- `SubAnnounceItem` has text and icons but no `PokemonData` back-reference. Session
  `20260920_201500_e6740439` proves its `PokemonIcon` field is IL2CPP type code 18
  pointing to `UnityEngine.UI.Image`, not the unrelated semantic-looking metadata
  type `.PokemonIcon`. The false inline decoder was removed. Popup holder ownership
  must come from the public name plus a unique current roster/slot join; do not
  request another popup-owner or popup-form memory capture.
- The reviewed Snow Battle Screen contains zero `BattleInfomationItem`/`EffectData`
  duration nodes. Do not repeat that memory hunt. Prefer world `EffectData`; when it
  is absent, use text start/end lines and a turn clock, leaving an initially observed
  mid-effect duration unknown.
- Opponent A/B has no accepted native opponent-object path. Continue using send-out,
  switch, faint, and Mega text plus uniquely named HUD/Battle Info joins.
- Crits, multi-hit counts, recoil, healing, immunity/effectiveness, move failures,
  and most ordered damage events are battle-text facts, not stable current-state
  memory fields.

### Text-first implementation plan

1. Treat `battle.pcb.jsonl.gz` as the durable ordered evidence source and
   `battle.txt` as its review rendering. Live helper input continues to consume
   native subtitle/popup changes, but every record must retain source sequence,
   timestamp, parser result, owner confidence, and any capture-gap boundary.
   `OpponentTextField.consume_archive_record()` now consumes PCB observation and
   health rows through the same reducer used live.
2. Build one event reducer keyed by battle epoch, world turn, side, public species,
   and slot. It may update persistent state only after a unique identity join.
   History browsing is a separate historical namespace and cannot replay into the
   live reducer.
3. Route opponent slot changes, reveals, boosts/status, Mega/form, field start/end,
   restrictions, and item/ability activations through that reducer. Preserve raw
   text for re-parsing.
4. Mark capture gaps and unanchored turn boundaries explicitly. Such observations
   may widen or annotate a range but cannot eliminate a build. The speed posterior
   now follows this rule: only same-world-turn equal-priority move order is hard.
   Sequence gaps, overflow, storage limits, and recorder/agent/message errors now
   invalidate opponent slots and speed-order state immediately. A single later
   send-out cannot repair A/B; a complete two-lead line establishes a fresh field.
5. Add annotated replay metrics per event class: observed events, correctly parsed,
   uniquely owned, duplicates suppressed, misses, and false positives. Promote a
   text-derived state field only with both positive and transition/reset fixtures.
6. Never use text to manufacture hidden information. If a move/item/ability has not
   been publicly revealed, keep the meta-build alternatives.

## Speed posterior and meta-build compatibility

The posterior's unit is a complete candidate bundle, not an independently clipped
Speed interval. Every Champions usage candidate retains its exact stat-point spread,
modelled nature, item, ability, and teammate assignment. The pinned simulator
produces stored/effective/action Speed for that bundle under the current field.

The service now:

1. loads up to all ten published spreads per active opponent;
2. builds a wider 24-bundle inference pool, preserving every per-species spread at
   least once when the budget permits;
3. applies all trusted equal-priority order facts as hard non-strict inequalities
   (a Speed tie remains possible);
4. removes the entire incompatible joint build, so the same posterior drives Speed,
   outgoing damage, incoming damage, and KO coverage;
5. caps the surviving posterior to four expensive damage/display contexts, while
   keeping a user-selected surviving candidate; and
6. retains the prior with a visible contradiction marker if every closed-world
   candidate is rejected.

Thus an observed high Speed can exclude a popular low-Speed stat-point build even
when the compatible fast build was below the four-build display cutoff. A focused
integration test covers a rank-5 fast Armarouge spread surviving after ranks 1–4
are mathematically rejected.

## Recommended execution order

1. Run the current-build A/B continuity recording and replay audit.
2. Add replay coverage for world-turn-anchored speed facts and capture-gap rejection.
3. Implement the durable PCB event reducer and compare it against the existing live
   `OpponentTextField` state on saved battles.
4. Opportunistically promote reviewed field/volatile/ability/item IDs.
5. Keep positive legality/readiness in Milestone B and hidden opponent internals in
   the meta posterior, not the memory reader.
