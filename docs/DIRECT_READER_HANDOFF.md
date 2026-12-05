# Direct reader: context, evidence and implementation plan

Updated 2026-09-17. This is the entry point for continuing the active direct-reader
work. It consolidates the retained findings; superseded chronological notes were
removed during repository cleanup.

## World-root acquisition (2026-09-17)

Heap enumeration is no longer the primary root-discovery mechanism. The live
reader polls `BattleLocalUserData._battleLocalUserData` every 400 ms, records the
runtime pointee class, and never calls `Get()` or `get__userData`. A live
`BattleScene` / `_cmdProductManager` reciprocal path is the second source.
`CmdProductManager.DuplicateBattleUserData` is conflict evidence only.

Optional battle classes that are missing at attach (`BattleLocalUserData`,
`WorldData`, `SideData`, `TeamData`, `EffectManagement`) are **rediscovered**
after battle UI readiness, up to 8 times at 1 s. Session
`20260916_162655_075e9856` is the negative that forced this: attach found
`BattleUserData` / `BattleScene` / `CmdProductManager` but not
`BattleLocalUserData` or `WorldData`, so the owned static was never polled and
the heap stayed implausible (245–256 hits, 0 live worlds). Clean
`stop.request`, `exit_code=0`, taps off. Fixture:
`tests/fixtures/direct_reader/world_root_session_20260916_162655_075e9856_v1.json`.

Ranked arbitration: owned local user → live BattleScene → unique live
`WorldData` (partial graph) → unique heap `BattleUserData`. Two present sources
must agree or the candidate is cleared. Two consistent cheap reads lock a root;
UI hub / scene change, destroyed pointers, a **moved owned pointer**, and
metadata mismatch invalidate it. Heap fallback runs every 8 s and is diagnostic
once locked. Class rediscovery does not invoke game methods.

Unavailable reasons are now split:

- `battle_user_candidates_implausible` — heap hits exist, none pass validation
- `battle_user_candidates_ambiguous` — multiple plausible live users remain
- `world_data_not_found`
- `owned_root_unavailable`
- `world_root_conflict`
- `world_root_pending` — battle UI is ready, owned pointer or required classes
  are still initializing
- `owned_pointer_moved` — the owned static now names a different live user;
  leftover objects may still be alive

World-only capture emits `battle_world_graph_partial` (weather/terrain/Trick Room
as global evidence; side orientation withheld). ShadowLoop still skips complete
tensors unless the world contract is satisfied. The helper may show HP/identity
with a **World data pending** footer and suppresses weather/field-sensitive
advice.

Session `20260915_223323_32f3584b` is an earlier **negative diagnostic fixture**
(`tests/fixtures/direct_reader/world_root_session_20260915_223323_32f3584b_v1.json`):
245–250 implausible heap hits, zero live `WorldData`, legacy reason
`ambiguous_battle_user_data`.

### Live validation (20260917_143313_db9c015c)

Positive on Champions **1.2.1 (3796)** after class rediscovery. Recorder started
on a menu; `stop.request` after results; `exit_code=0`; taps off. Fixture:
`tests/fixtures/direct_reader/world_root_session_20260917_143313_db9c015c_v1.json`.

Attach still missed `BattleLocalUserData` / `WorldData` / `SideData` /
`TeamData` / `EffectManagement`. Rediscovery attempt 1 found all five. Owned
static pointee was `PKB.Battle.BattleUserData`. Root locked from
`owned_local_user` **448 ms after rediscovery** (10.7 s after battle-UI-graph
ready, while those classes were still initializing). 633 non-partial world
graphs, two sides, local team expanded, opponent opaque. Heap stayed noisy
(246–257 `BattleUserData`, 4–15 live `WorldData`) and the owned lock was
retained (`last_unique_still_alive`). Unavailable events (26) were only
pre-lock (`world_root_pending` / `battle_user_data_not_found` /
`owned_root_unavailable`). Grassy Terrain MdId 28 joined; weather id 0 the
whole match. A.6 canary had 408 world-graph rows and **zero**
`world_graph_unavailable` blockers. World `PositionData` occupants can now
establish field `a`/`b` without target-select; that canary blocker is no
longer target-only.

Do not treat this as Milestone B or ordinary live-helper authorization.

### Consecutive session (20260917_145057_7177e17d)

Same Champions PID after the session above; classes were already initialized,
so rediscovery did not run. Fixture:
`tests/fixtures/direct_reader/world_root_session_20260917_145057_7177e17d_v1.json`.
Clean `stop.request`, `exit_code=0`, taps off.

The owned static still pointed at the **previous** battle for ~17 s
(user `0x720bac30d930` / world `0x720babe86780`, 18 graphs, turn 7, Grassy
Terrain). `BattleUIHub` then vanished; 20 `battle_user_candidates_ambiguous`
events followed. A second `owned_local_user` lock used a new user/world pair
and captured the new match (1082 graphs, turns -1..13, Grassy Terrain MdId 28,
weather 0, no side hazards). No `world_graph_unavailable` after that lock.
A.6 canary: 518 world-graph rows, zero `world_graph_unavailable` blockers.

The leftover graphs while `_battleLocalUserData` still named the previous
battle (results / team preview, ~17 s) are accepted. The keep-alive bug was
that JS ignored a **moved** owned pointer until the hub vanished. Cheap owned
polls now run while locked; a new live user emits
`battle_world_graph_root_invalidated` (`owned_pointer_moved`, non-sticky) and
two consistent reads lock the new root. Weather and Tailwind/screens are still
unseen on 1.2.1.

## Native on-field slot mapping (2026-09-17)

A locked world root makes `PositionData` available, but compact world
observations previously kept only `position_objects` and dropped
`RegistedPokemon`. Slot identity then depended on target-select (or HUD/carry
after a mapping). That is the remaining large helper fail-close:
`stable_battle_slot_mapping_unavailable`.

Offline audit of raw session `20260914_110618_89966d2d` world graph **3524**
vs target UI **3523/3537**: local `SideIndex` 1, array index 0 empty, index 1
`0x7fd8be163d80` Rillaboom → slot `a`, index 2 `0x7fd8be151000` Golisopod →
slot `b`. `PosInf.prefixHex` is `01000000` on every local position and
`00000000` on every opponent position; it is **not** left/right.
`LastRegistedPokemon` is not the current occupant. Local side is the unique
intersection with the proven player roster; do not assume
`SideIndex == LocalPlayerTeamIndex`. Fixture:
`tests/fixtures/direct_reader/world_slot_session_20260914_89966d2d_v1.json`.

Compact world rows now emit, for each position, `array_index`,
`position_object`, local `registered_pokemon_object`, `validation`
(`current` / `empty` / `withheld` / `fainting` / `unavailable`), and
diagnostic `posinf_prefix_hex` / `last_registered_pokemon_object`. Opponent
Pokémon stay opaque.

The ingest resolver can establish `a`/`b` from those occupants without
visiting target-select. Fail-closed requirements: trusted complete world
root, doubles layout (indices 0/1/2, 0 not locally occupied), two distinct
current player-roster objects, coherent UI/world times, and no target
disagreement. Null, fainting, mid-switch (`LastRegisted != Registed`), stale,
or contradictory registrations stay unavailable. Two distinct world capture
times must agree before a newly changed pair is promoted. World-root
replacement and scene/identity changes invalidate the mapping. Target-select
remains independent cross-check truth (agree = keep target; disagree = fail
closed). Same-session replay: `stable_battle_slot_mapping_unavailable` 3988 →
3337 of 4404 packets; 171/171 reviewed target overlaps agree; zero incorrect
mappings; taps / `state_authority` / `command_ready` stay false.

A short current-build recording with an initial pair, one switch, and a
target screen is the remaining live check. Open Battle Info once if opponent
types/ability/item should appear; the helper reads those from the visible
panel icons and labels, not opponent `PokemonData`. A deliberate double
replacement is optional if a saved recording cannot cover it. This is not
Milestone B.

The helper HUD can show player A/B from reviewed world array indices 1/2
joined to player-owned native HP even when ingest identity is incomplete.
Opponent A/B come from native subtitle order, with enemy HUD HP% and Battle
Info icons joined by unique public name. Those opponent slots do not read
opponent `PokemonData`. Clone apply still requires the complete 6-mon
GroupIndex fingerprint.

## Morning check-in (2026-09-14)

Native world capture recorded on `20260914_110618_89966d2d` with non-opaque
`EffectData` and `PositionData`. Reviewed field IDs (Sandstorm / Grassy Terrain /
opposing Tailwind) apply to the **A.3 private clone only**. A.3 and A.4 are
complete for the agreed scope. A.5 is **complete** as operational follow +
OCR failover (ShadowLoop tails the recorder's journal; it does not attach
Frida). A.6 is **complete** as a logs-only canary:
live capture is `record_direct_battle`; no-tap ShadowLoop policy logging is
`scripts/replay_direct_shadow_loop.py` on that journal, or live follow via
`--follow-direct-journal`. Taps /
`command_ready` / `state_authority` stay false. Do not run `shadow_loop --live`.

Compact-log session `20260914_140140_ee586b33` validated the no-PNG default
(`record_screens=false`, live `battle.log`, 186 world graphs, clean
`exit_code=0`). Team Screen TMP joins: Mega Raichu ability **99** = No Guard
(ui graph 3931), Incineroar item **158** = Sitrus Berry (ui graph 4027).
MdId hunting is no longer a gate: unknown IDs stay fail-closed and are
logged in `native_ids.jsonl` for later offline joins. Native sentinel
values such as ability `-1` are counted separately and are not join
targets. Default
`memory-battle` journals now store observations instead of 1 Hz raw graphs
and skip the duplicate `ui_text_snapshot` dump.

### What landed after those answers

- Native Battle Screen duration rows stay **shelved**. Do not recapture the
  same Battle Screen.
- Unknown native weather, world/side effect, and player-volatile MdIds now
  add legality blockers and A.3 ingest withheld fields. Reviewed Sandstorm /
  Sun / Grassy Terrain / Tailwind / Light Screen apply. Pokémon-level MdIds 49/56/66/5/15
  stay unnamed.
- Session `20260914_133006_3553ba26` joined weather id **1** to sun
  (`The sunlight turned harsh!`, Torkoal Drought, frame 143). Misty Terrain
  was subtitle-only after the last world graph. Compact `battle.log` is now
  the default debug sidecar; 1 Hz PNGs are opt-in with `-RecordScreens`.
- `WorldData` / `BattleUserData` / `SideData` / `TeamData` are recorded on a
  sibling graph `focused_world_native_v1` (`battle_world_graph_candidate`).
  The reader finds a unique `BattleUserData` instance; 0 live instances emit
  `battle_world_graph_unavailable`. After a unique root is held, leftover
  heap hits no longer evict it while that pointer is still alive
  (`battle_world_graph_root_retained`). Capture includes weather
  id/lifespan/elapsed, `GameElapsedTurns`, world and side `EffectList` rows,
  and both team lists. `SourcePokemonData` is recorded as a join key only
  and is never marked player-owned. Timers, BGM, and API team blobs are
  omitted. Player-owned extras now also include Illusion, `IsEnterField`,
  last HP ratios, and default move slots.
- Team lists are included: `TeamData.IsLocalPlayer` plus `_arrayPoke` /
  `_arrayEntryPoke`. Local-player `PokemonData` expands (including
  `FieldEffectManagement`, `VolatileEffectManagement`, `IsSubstitute`).
  Opponent team Pokémon stay `{opaque, withheld: not_proven_player_owned}`.
  There are two empty-namespace `TeamData` types; metadata keeps only the
  roster type that has `_arrayPoke`.
- Observation emits `native_world_candidate` and copies
  `game_elapsed_turns_candidate` onto the UI packet for the subtitle
  tick-down clock. Reviewed native weather/terrain/Tailwind names apply on
  the A.3 private clone. A.2 replay does not apply them. Inferred weather
  apply stays default-off.
- Persistent history storage on build 1.2.1/3796 is now evidenced as
  `System.Collections.Generic.Dictionary`2`, not a list. September 21 captures
  repeatedly reached that wrapper but did not expose its entries. The reader
  now expands only reviewed dictionary bookkeeping (`_count`, `_freeCount`,
  `_version`) and preserves the `_entries` reference as opaque diagnostic
  evidence. Do not assume an Entry stride or decode form/gender yet; either use
  a future capture to establish that layout or open Battle History to populate
  the existing visible-list fallback.
- Subtitle field inference v2 remains the fallback. High-water history
  browse is ignored; one +3 item extension remains. Inferred weather apply
  stays default-off.
- Reviewed MdId names now write the private clone when packet candidates
  match `champions_mdid_review_v1.json`. Empty item 0 sets `item=""` and
  `item_revealed=True`. Unknown IDs stay unapplied. `promotion` stays false.
- Compact-log session `20260914_140140_ee586b33` wrote live `battle.log` with
  zero PNGs. Ability 99 / item 158 now accumulate in the MdId table from Team
  Screen TMP text. `|-mega|` protocol lines use `target_name`.
  `events.jsonl` on that session is still a forensic dump (~133 MB): 59 MB UI
  graphs, 43 MB 1 Hz text snapshots, 27 MB world graphs. `battle.log` is 2 KB.
  Default recordings now omit those text snapshots and store graph
  observations instead of raw node tables. Use `--raw-journal` or
  `-RecordScreens` for the full dump. Live `memory-battle` also writes
  `native_ids.jsonl` / `native_id_review.json` / `unnamed_volatiles.jsonl`
  so unnamed MdIds can be joined later without scanning the journal, plus
  `a6_canary.jsonl` for the private-clone canary. Packet-local faint negatives
  now cover both move owners and switch rows. Same-occupant faint applies from
  native `IsFainting` / `hp==0`.
- A.5 is **complete** as operational follow + OCR failover. Modes are
  `ocr` / `direct-shadow` / `direct-primary-no-input`. Direct backends cannot
  enable taps. ShadowLoop follows the recorder-owned `events.jsonl` with
  `--follow-direct-journal` (byte-offset tail; the file may not exist yet).
  Reader death (`error`, `integrity_failed`, unexpected detach, finished,
  follow-stale after the first row, unreadable/corrupt journal) latches OCR
  rollback and **does not copy** clone state onto `self.tracker`. Missing
  world graphs stay fail-closed skips, not backend failover. `direct-shadow`
  keeps OCR as production while the clone follows. A.6 is **complete** as a
  logs-only canary. Live `record_direct_battle` writes `a6_canary.jsonl`.
  Offline ShadowLoop replay still uses `--direct-journal` (immediate return).
  OCR stays diagnostic and is never blended. Taps stay off. Do not
  run `shadow_loop --live`. Milestone B is a separate ask.
- A.4 is a complete fail-closed **negative sketch**. Choice lock, zero-PP, and
  reviewed switch-error negatives are packet-local and do not persist.
  `command_ready` remains false. Widget interactability and legal-bench rows
  are not positive authority. Unreviewed switch error codes block. Complete
  positive masks, persistence, and taps belong to Milestone B.
- Focused gate is **263 passed** after native faint apply, idle faint vacates
  the zombie slot, unnamed-volatile context, the A.6 canary sidecar, compact
  policy digest, no-tap ShadowLoop journal replay / fail-closed policy
  source, and A.5 journal follow + OCR rollback.

### Next recording

Do not recapture sun, sand, grassy, status 1–6, Battle Screen duration UI,
or named MdIds. Unknown native IDs stay fail-closed; the review table is
opportunistic only. Default `record_direct_battle` writes compact observations,
the standardized `battle.pcb.jsonl.gz` archive, and derived `battle.txt`.
Pass `-RecordScreens` or `-RawJournal` only for a forensic dump.

```powershell
New-Item -ItemType File -Path .\logs\direct_reader\SESSION\stop.request
```

Session `20260914_110618_89966d2d` recorded **203** world graphs on one
`BattleUserData` root. `EffectData` fields expanded (MdId / LifeSpan /
Elapsed). `PositionData` expanded; opponent `RegistedPokemon` stayed withheld.
Screen-joined: weather id **4** = Sandstorm, world MdId **28** = Grassy Terrain,
side-0 MdId **8** = opposing Tailwind. Those names, plus Tailwind remaining
(`lifespan - elapsed`, min 1 while listed), apply on the A.3 private clone.
A.2 replay does not apply them. Pokemon-level MdIds 49/56/66 stay unreviewed.
Do not recapture the same Battle Screen.

Session `20260914_133006_3553ba26` joined weather id **1** to sun (Torkoal
Drought, `The sunlight turned harsh!`, frame 143). Grassy Terrain MdId 28
reappeared. Misty Terrain was subtitle-only. Player volatiles 5/15 on
Rillaboom overlap Taunt+Encore; 56/66 still follow Golisopod Protect without
per-id labels.

Session `20260914_140140_ee586b33` is the compact-log validation (127 MB vs
708 MB with PNGs). Weather id 1 and MdId 28 reappeared. Team Screen TMP
joined Mega Raichu ability 99 to **No Guard** and Incineroar item 158 to
**Sitrus Berry**. Player volatile lists were empty; the last world graph
(5441) is before Protect (5468) and 5445 is `ambiguous_battle_user_data`,
so this does not name 56/66. No mega-ability popup for Raichu; Charizard
Drought still popped.

Session `20260914_023045_ac3150b6` was the first world-graph recording, but
`EffectData` and `PositionData[]` were opaque there.

### What “history browsing” means

`BattleHistoryManager._selectTurn` is which history **page** is selected, not
a proven “the battle just advanced” clock. Opening history and scrolling
5→4→5 would look like two turn changes if we decremented on every increase
of the last-seen value. High-water mark: browse 5→4→5 does nothing; a real
advance 5→6 decrements once. First sighting of weather mid-battle still
starts at the default span (5 for Snow), not the true remaining; native
`WorldData` elapsed/lifespan would fix that.

### Why the private tracker clone matters

`DirectTrackerShadowAdapter` applies evidence to a **private
`LiveBattleTracker` clone**. It is never the production OCR / `ShadowLoop`
tracker and never the tap executor. That clone is the A.3 rehearsal of the
state later policy tensors would see. If snow is up and the clone’s
`field.weather` is still `""`, a later memory-primary decision would treat
the field as clear. Applying inferred weather only changes this shadow
clone, and only when `apply_inferred_field_effects=True`. Default stays
**false** until you explicitly approve that apply. `state_authority`,
`tracker_apply_authorized`, and `command_ready` stay false either way.

### What still needs the user

1. **MdId names are opportunistic.** Ability 22 is Intimidate; 99 is No Guard;
   item 158 is Sitrus Berry. Unknown IDs stay unapplied, block affected
   decisions, and are logged in `native_ids.jsonl` for later joins. Do not
   recapture the same Battle Screen or hunt remaining Pokémon-level MdIds
   49/56/66/5/15 as a milestone.
2. **Inferred weather apply** stays default-off. Native reviewed field names
   already apply on the A.3 private clone; A.2 replay does not.
3. **Popup ownership.** Closed. Do not request another popup-owner capture.
4. **Live Champions / A.5 follow + A.6 logs.** A.5 follow: recorder owns
   Frida; ShadowLoop tails that session with `--follow-direct-journal`.
   A.6 logs-only capture is still `record_direct_battle`. Offline policy
   logging is
   `python -m scripts.replay_direct_shadow_loop logs/direct_reader/SESSION`.
   OCR stays diagnostic. Stale-active and missing world graphs fail closed.
   Taps stay off. Do not run `shadow_loop --live` or flip `command_ready` /
   `state_authority`.

A.3, A.4, A.5, and A.6 are **complete** for the agreed scope. Deferred long-term
items are listed in the A.3/A.4 milestone sections below. Milestone B remains
a separate ask.

### Pokemon-level volatiles (what that means)

Field effects sit on the **battle**, not on one Pokémon:

- **Weather** is `WorldData.CurrentWeatherId` (Sandstorm was id 4).
- **Terrain** is a world `EffectList` row (Grassy Terrain was MdId 28).
- **Side effects** such as Tailwind sit on `SideData.EffectList` (opposing
  Tailwind was MdId 8).

A **Pokémon-level volatile** is an effect attached to one `PokemonData` through
`VolatileEffectManagement` (or that Pokémon's own `FieldEffectManagement`). In
Champions these are the same `EffectData` rows (MdId, LifeSpan, Elapsed), but
the owner is a single Pokémon. Typical examples the policy actually cares about:

- Protect / Detect (and the consecutive-Protect streak)
- Substitute
- Taunt, Encore, Disable
- confusion, seeded, yawn, and similar slot-only states

They are **not** weather or terrain. Session `20260914_110618_89966d2d` recorded
three such MdIds on the player team: **49** (Mega Golisopod and Incineroar),
**56** and **66** (both on Kingambit, overlapping Protect lines). LifeSpan and
Elapsed were 0, so they are presence flags, not a remaining-turn clock. They
stay unnamed until a unique screen label joins each id. Observation copies
those rows onto expanded local Pokémon only; opponent Pokémon stay withheld.
Seeing an unreviewed player-volatile MdId now adds
`unknown_player_volatile_effects` to the legality snapshot and A.3 ingest
withheld fields, so Protect-streak / disable decisions are blocked instead of
treating `protect_counter=0` as known.

## Continuation update: guarded native-v2 and native-v4 battle evidence

### Champions UI terminology

- **Battle Info** is the umbrella interface containing multiple views.
- **Team Screen** is the roster view shown in the reference image. Its center
  Pokémon summary (Moves & More / Stats, ability and held item) is toggled with
  **View Summary / Hide Summary**. A bottom-right **Back** button may remain on
  an ordinary Team Screen entered from a Pokémon command; after a legal roster
  row is selected it can be replaced by the **Switch in / Cancel** context menu.
  Neither Back nor the internal `_changeOverView` flag proves that the screen is
  read-only or switch-disabled.
- **Battle Screen** is the separate Battle Info view containing weather and
  related field conditions.
- Internal class/field names such as `BattleInfomationManager` and
  `_changeOverView` are retained in code and evidence reports because those are
  game implementation names; they must not be presented as the visible screen's
  user-facing name.

Independent move ownership is implemented without opening the team menu. The
null-team Choice-lock fixture joins the active move manager, Battle Top player and
exactly one target-button `PokemonData` reference to screenshot-reviewed Staraptor.
The populated-team fixture still joins Farigiraf. Duplicate, conflicting,
unavailable, inactive or truncated evidence withholds the snapshot-only identity.
Choice-lock feedback binds only to that active owner/menu: the three disallowed
moves are false, the allowed move remains unknown overall, and nothing persists.

Guarded live session `20260911_212139_64277abd` completed the requested move,
target, Team Screen summary, history and natural-popup checks. It saved 188 frames and 160
untruncated graphs, ended by operator stop with an expected detach, and has no
integrity failure. `focused_ui_native_v2` now reads only player-owned
`PokemonData`: opponent references remain opaque with
`withheld=not_proven_player_owned`. Session `20260911_211630_bb558e98` preceded
that fairness guard and must not be used for extracted opponent internals.

Reviewed results from the guarded session:

- Frame 120: Vanilluxe owns Blizzard 8/8, Freeze-Dry 20/20, Protect 8/8 and Ice
  Shard 20/20. Native slots, PP, move IDs and UI labels agree exactly. Metadata
  target codes map Blizzard to `opponent_all`, Protect to `oneself`, and the two
  single-target moves to `selected_other_single`.
- Frame 123: the Blizzard target screen confirms `opponent_all`. It also disproves
  the old `TargetIndex >= 0` legality idea: every row was `-1` while both opponents
  were visibly valid. Complete per-target legality remains unknown. A new capture path
  preserves inline `SelectPosition[]` values instead of treating value types as
  managed pointers; later native-v4 recordings resolve its battle-relative
  position groups and two bounded single-target selectability scopes.
- Frame 129: native player state matches Vanilluxe 178/178, Ice, no status and all
  stage labels ×1.0. The Team Screen summary also owns Snow Warning, Never-Melt Ice and the
  selected Snow description. Positive status codes other than the later reviewed
  regular-poison code 4, effect titles/durations and transformed non-Mega forms
  remain unpromoted.
- Frames 140/143: native history selects turns 5/4 and preserves 22/13 entries in
  `_dataList` order. Typed subject side/species/form candidates and visible HP
  percentage transitions match the reviewed rows (including Farigiraf 76→56 and
  Golisopod 78→0). Scrolling history is evidence only and is never replayed into
  current battle state. Ordered extraction now fails closed for the entire entry
  list if any native row or content object is missing/unavailable, rather than
  silently presenting a shortened list. `history_order_completeness_review_v1.json`
  passes 16/16 against clean `observations_history_complete_v1.jsonl`; event
  authority remains false.
- Popup state 2 coincides with the visible Vanilluxe/Snow Warning and
  Grimmsnarl/Lum Berry banners. Content change + rising animation + state 2 emits
  one episode candidate; heartbeat and later animation phases do not. Reviewed
  collection index 0 banners render on the player side and index 2 banners on the
  opponent side. The adapter now exposes that limited `side_candidate`, but keeps
  `side`, battle slot and authoritative activation unresolved.

`observations_guarded_v6.jsonl` is the latest replay; v6 adds channel source
timestamps used by the aggregate age audit. The reviewed v5 output remains
immutable as the input named by its shadow report. Both explicitly handle the
real shutdown race where queued samples arrive after `operator_stop`: the stop
request closes the state barrier while samples drain, expected detach/finish end
the journal, and later data poisons integrity. A fresh adapter is required for a
restart. The outside-battle session `20260911_205813_5cad283c` remains a clean
negative lifecycle sample.

Repeatable shadow report `shadow_comparison_v2.json` uses
`tests/fixtures/direct_reader/guarded_shadow_review_v1.json`: direct reading passes
44/44 reviewed checks. Legacy screenshot/OCR passes 7/11 on the same frames with
the CNN available and misses both visible popup banners. This is a small reviewed
window, not a production gate. No further Champions interaction is currently
required.

Native-v4 live session `20260912_020931_e7ffb2dc` remains the current reviewed
positive sample:
237 screenshots, 212 graphs, zero truncation, clean expected detach and no replay
integrity failure. `observations_v5.jsonl` has 270 packets, 240 UI snapshots, 243
HUD snapshots and one popup episode candidate. Review fixture
`native_v4_review_v1.json` passes **42/42** checks in `shadow_comparison_v4.json`.

The immediately preceding native-v3 session `20260912_020352_0392fc0f` is
quarantined from state extraction. Its first live bytes proved that
`SelectErrorCode[]` uses one-byte elements, not the initially assumed four-byte
stride; capture was stopped as soon as adjacent bytes were observed. Native-v4
uses one-byte error elements and four-byte `SelectPosition` elements. The v4
session did not encounter a populated switch-error array.

Passive session `20260912_143440_6b7253ba` subsequently captured the missing
switch window: 596 screenshots, 503 bounded UI graphs, clean detach and no
recorder failure. Replay `observations_v3.jsonl` contains 662 packets and 18
switch-selection snapshots. The stable 18-second window is summarized in
`logs/direct_reader/switch_evidence_audit_v5.json` as one deduplicated state with
18 occurrences. The values remain non-authoritative until all enum cases are
reviewed.

The same v4 replay contains seven deduplicated popup show candidates. The reviewed
index-to-side rule classifies Staraptor/Intimidate, Vanilluxe/Snow Warning and
Farigiraf/Armor Tail as player-side, and Aerodactyl/Unnerve, opposing
Kingambit/Defiant, Kingambit/Chople Berry and Basculegion/Life Orb as
opponent-side. All seven remain activation candidates rather than verified battle
events, and no battle slot is inferred.

The capture corrects two ordering assumptions. `PlayerPokePlate.Index` is the
visible plate row, while `PokemonData.GroupIndex` is the stable six-member roster
slot and the index used by `SelectErrorCode[]`. The direct reader now exposes the
former only as `plate_index_candidate`, uses the latter as canonical `team_index`,
and fails closed on missing or duplicate group indices. In the reviewed state,
code 3 occurs for both fainted brought Pokémon and code 2 for both unbrought
Pokémon. Screen review of frames 406–416 resolves the remaining rows: Camerupt
is the current active and has code 5, while frame 409 visibly offers **Switch in**
for living bench Farigiraf, which has code 1. The adapter now exposes the limited
mapping 1=legal bench, 2=unbrought, 3=fainted and 5=current active only for the
reviewed native-v4 `_changeTiming=2` state. Unseen codes, other timings, complete
enum semantics, state authority and command readiness remain unresolved.

Mega and plate processor back-references are live-populated. Mega candidates
require manager/button/processor/Pokemon back-references to agree. Frames 149–151
review Camerupt's Mega control: frame 150 has active, selected, interactable and
CanMega true with MegaLock false. The later subtitle reports Mega Camerupt and
native `mega_mode` remains true through frame 230. `game_legal` stays null.

`SelectPosition` now has screenshot-grounded, snapshot-relative side masks. The
absolute `0x06` and `0x30` groups can swap sides between battles, so they must
never be labeled statically. Session `20260912_020931_e7ffb2dc` has Blizzard,
Hyper Voice and Heat Wave selecting opponent group `0x06`, with player group
`0x30`. Session `20260912_233653_041e134d` has the opposite orientation:
Hyper Voice selects opponent group `0x30`, Camerupt Protect selects self at
`0x04`, and Kingambit's other-target list `[0x20, 0x10, 0x02]` includes both
opponents plus its ally while excluding self. The adapter labels groups only
when uniquely owned opponent-all and oneself moves in the same snapshot agree
on complementary groups; missing or conflicting orientation fails closed.
`target_orientation_review_v1.json` passes 25/25. On an active target screen,
native `_myselfIndex` 2/3 now maps target-button array positions 2/3 to the existing left/right tracker slots
A/B. Both player-only `PokemonData` back-references, their labels, distinctness,
and `_myselfIndex` consistency are required. All 19 live target snapshots agree:
14 map Vanilluxe/Farigiraf to A/B and the 5 post-switch snapshots map
Camerupt/Farigiraf to A/B. Inactive cached target canvases are rejected. Both
opponent slot identities and persistence between command screens remain unknown.

For the reviewed `selected_other_single` and `selected_friend_single` scopes,
array position plus the dynamically oriented position mask and occupied button
evidence now yields a per-position `selectable_candidate`. Occupancy requires
both a non-null native Pokémon reference and a non-empty label. Frame 278 yields
both opponents and Farigiraf as selectable while excluding the acting Kingambit.
Frame 458 excludes the empty first opponent panel even though its stale
`TargetIndex` remains 0. `target_selectability_review_v1.json` passes 37/37
against clean `observations_v4.jsonl`. Earlier v4 frame 160 shows Helping Hand
with only Camerupt visibly selectable while every `TargetIndex` is -1;
`target_friend_selectability_review_v1.json` passes 19/19 against clean
`observations_target_selectability_v1.jsonl`. These cases confirm why
`TargetIndex` is not legality. The adapter still leaves
`individual_target_legality`, every option's `game_legal`, command readiness and
state authority unknown/false; other scopes are not promoted by this rule.

Replaying the earlier broad battle also exposed that `ChangePokemonManager`
remains active throughout ordinary Team Screens. Sixteen apparent switch phases
were reviewed against frames 76, 285 and 381 and were roster views rather than
prepared timed replacements. `_changeOverView=true` now produces a neutral
`team_screen` observation and never switch legality, even if a retained error
array is present. A timed switch candidate requires `_changeOverView=false`,
`_changeTiming=2`, and a complete GroupIndex-aligned error array.

Session `20260912_172403_582ff7e5` adds exact screen/graph confirmation: frame 49
is a Team Screen with summary and Back button. Its nearest native-v4
graph is sequence 1465, 140 ms away, clean and untruncated; `_changeOverView=true`,
`_changeTiming=0`, `PlayerPokePos=1`, and `_selectErrorCodes` is null. The capture
therefore validates the ordinary Team Screen state but says nothing about whether
a selected roster row could offer a switch.

User-recorded session `20260912_214542_dd1b3251` provides the decisive correction.
Frames 114 and 138 were entered from the Pokémon command on Farigiraf's and
Staraptor's turns and still show Back. Both pair to `_changeOverView=true`,
`_changeTiming=0`, `PlayerPokePos=1`, and no usable switch-error evidence. Frame
141 visibly shows **Switch in / Cancel** after selecting Kingambit; the change
manager is inactive in the nearest graph and the existing capture did not own
the context-menu fields. Review fixture `team_screen_review_v1.json` passes 24/24
against `observations_v2.jsonl`. The session has 444 frames and 415 graphs. It
ended with a handled Ctrl+C, expected detach and `finished`; replay now treats
the interruption as a closed state barrier while queued samples drain, so the
session is integrity-clean without allowing state after shutdown.

User-recorded session `20260912_225903_500f0875` cleanly separates the two
Switch in / Cancel cases. Frame 154 is the forced replacement; frame 155 is used
for direct comparison because its graph was sampled after the context menu
appeared. Frame 182 is the manual switch during Camerupt's turn. Both menus have
native context-menu label code 2, two active buttons, current/select index 0 and
input enabled. The parent `_changeTiming` is 2 for forced replacement and 0 for
manual switch. The adapter therefore emits `menu_kind_candidate=switch_in_cancel`
and `switch_kind_candidate` of `forced_replacement` or `voluntary`. Review fixture
`switch_context_modes_review_v1.json` passes 22/22 against the integrity-clean
`observations_v2.jsonl`. Choice-index semantics, selected Pokémon and command
readiness remain unresolved in this recording.

User-recorded native-v4 session `20260912_233653_041e134d` closes the selected
context-menu ownership gap. Frame 93 visibly highlights Kingambit with its summary
open and Switch in / Cancel present. The untruncated graph sampled during that
stable screen has context label 2, two active buttons, input enabled and
`_changeTiming=0`; `ChangeOverView._pokemon` joins by exact object identity to the
unique player plate named Kingambit with `GroupIndex=3`. Review fixture
`switch_context_ownership_review_v1.json` passes 12/12 against the clean replay.
Across the full recording, all 16 visible context-menu snapshots have a unique
native selected owner: 14 voluntary Kingambit snapshots and two forced-replacement
Camerupt snapshots. This is snapshot-local ownership only and does not make the
menu command-ready or authoritative.

User-recorded native-v4 session `20260913_135429_9886782d` closes regular-poison
semantics for player-owned Pokémon. Incineroar changes from status code 0 to 4 at
sequence 2375 immediately before the owned subtitle “Incineroar was poisoned!”;
Milotic changes from 0 to 4 at sequence 6777 immediately before “Milotic was
poisoned!”. Across the replay, code 4 is retained in 762 Incineroar and 324
Milotic owned snapshots. Frame 645 shows Milotic selected on the Team Screen at
10/202 with the poison icon; frame 659 shows the same native owner and values on
the Battle Screen with `Poisoned`, Competitive, Leftovers and matching stat
multipliers. The adapter now maps only code 4 to Showdown `psn`; all unseen
positive codes remain null and the enum is explicitly incomplete. Review fixture
`positive_status_review_v1.json` passes 27/27 against clean
`observations_positive_status_v2.jsonl`; state authority remains false. The same
session also provides a clean before/after current-form check: frame 173 shows
selected base Golisopod as Bug/Water with `mega_mode=false`, frame 357 shows
selected Mega Golisopod as Bug/Steel with `mega_mode=true`, and the native change
precedes the explicit Mega-evolution subtitle. The separate
`current_form_types_review_v1.json` comparison passes 14/14. This validates the
Mega flag and current-type change, not arbitrary non-Mega transformations.

No new run is needed for selected Team Screen summary ownership. Broad session
`20260911_112942_18955cf9` captured `ChangeOverView._pokemon` under its older
policy. At frames 76, 285 and 381, graph sequences 2074, 4428 and 5615 point to
Kingambit exactly while its visible plate row changes from 3 to 0. The bounded
policy now retains `_pokemon`; a future context graph can join it to the native
roster without a name-only or row-position guess.

The side-effect-free `direct_tracker_shadow` projection now carries explicit UI
source timestamps, player-only roster evidence and a tracker-shaped candidate
boundary. Ordinary move-menu frames project all six roster rows and exact HP but
emit no tracker update because slots are unknown. Reviewed target frames emit a
complete two-player-slot candidate with an explicit snapshot-only blocker. Even
that complete current-screen mapping has `tracker_apply_authorized=false`;
production state is untouched.

`scripts/summarize_direct_shadow_coverage.py` now audits unique sequenced native
snapshots so repeated replay packets cannot inflate coverage. Across the guarded
native-v2 and native-v4 windows, move ownership is present on 30/30 actual move
menu snapshots, target ownership on 35/35 target snapshots, and every one of
2,184 player roster rows has valid HP and current types. Native move PP is
complete on all 364 UI snapshots. The reviewed direct aggregate is 86/86; legacy
OCR is 7/11 on the one fixture with comparable OCR annotations. This does not
generalize beyond the reviewed fields. All 19 native-v4 target snapshots have a
complete two-player-slot mapping; 38 roster rows carry those snapshot-local
slots. No slot identity is persisted into other command screens. The timed
replacement adds 18/18 aligned switch-option snapshots with four limited reviewed
error meanings, and the latest Team Screen fixture adds 24/24 checks; neither has
yet been folded into the older aggregate coverage report. The later poison
session adds separate 27/27 positive-status and 14/14 current-form/type
comparisons. Its session-specific coverage report records 901/901 mapped
positive-status rows and 41/41 aggregate reviewed checks; it remains separate
from the older cross-session aggregate report.
First-observed source age is reported separately from processing
or command latency: UI p50 is 422/438 ms and p95 is 616/937 ms in the two
sessions. The three-session report is
`logs/direct_reader/shadow_coverage_native_v4_v8.json`.

`scripts/audit_direct_switch_evidence.py` classifies active change-manager graphs
without treating an ordinary Team Screen as a switch phase. Its latest report is
`logs/direct_reader/switch_evidence_audit_v5.json`: the timed replacement contains
18 prepared native-v4 occurrences, deduplicated to one stable state. The latest
user recording contains 42 active Team Screen graphs and no prepared timed
switch sample; 10 retained an error array, demonstrating why array presence alone
is insufficient. A prepared sample requires native-v4, `_changeOverView=false`,
`_changeTiming=2`, an active switch controller, six uniquely joined GroupIndex
values, and one one-byte error code per GroupIndex.

Focused regression result: **143 passed** (the 122-test baseline plus five
Milestone A.1, three A.1.1, three A.1.2, three A.1.3, three A.1.4, and four A.1.5 regressions), plus JavaScript and
Python syntax validation.

## Objective and current decision

Replace unreliable screenshot OCR with passive direct extraction from Pokémon
Champions running in rooted LDPlayer. Preserve screenshots as comparison evidence
and replay material. Eventually supply the existing state tracker and policy with
validated observations, rather than redesigning the trained model or tap executor.

Feasibility is demonstrated for reading UI-owned memory. Production replacement
is NOT complete: ownership, visibility, event completeness, legal actions and
restart behavior still gate it. The production OCR/control path is unchanged.
Current observations explicitly carry state_authority=false and unresolved fields.

The user authorized implementation toward this migration and passive live checks.
They play manually and will help boot Champions or install major software when
needed. Do not send game inputs or start the live bot as part of this observation
work. No further manual interaction is currently needed for the captured cases.
Finish available offline work before requesting another battle.

## Environment and operating rules

- Workspace: `C:/Projects/Fun/PokemonChampBot`.
- Read repository `AGENTS.md`, `docs/AGENT_HANDOFF.md`, README and architecture map.
- Python: `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe` (3.11).
- Last verified ADB: `C:/LDPlayer/LDPlayer14/adb.exe`, serial `emulator-5554`.
  LDPlayer was reinstalled during this project: verify the path/device before use.
- Package: `jp.pokemon.pokemonchampions`; reviewed game version 1.2.1 (3796).
  Previous reviewed builds remain listed: 1.2.0 (3762) and 1.1.5 (3191).
- Metadata SHA-256:
  `c2fc7164b5009431940fca93e6bcccca00dbb909de00f7eeb055b75a1608ab57`.
- Frida tooling is pinned at 17.17.0. Existing wrapper validates its binary and
  starts/stops only its owned server. Root was enabled by the user.
- Reader performs memory reads; no hooks, game function calls or memory writes.
  Keep new field paths bounded and validated against installed metadata.
- The worktree contains substantial unrelated changes. Do not reset, overwrite,
  commit everything, or commit `.env`, large logs, or team backups.
- No recorder is currently running from the completed probe. Check actual current
  processes before starting another; do not assume the game remains open.

## What exists

1. `src/cv_bridge/direct_reader.py`: attach lifecycle, version/hash validation,
   sequenced evidence journal, screenshots, recording limits and failure handling.
2. `src/cv_bridge/direct_reader_memory.js`: passive Frida reader for owned HUD,
   internal `BattleInfomationManager`, text, focused UI object graphs and popup timing.
3. `src/cv_bridge/il2cpp_metadata.py`: installed metadata parser and reviewed types.
4. `src/cv_bridge/direct_ui_policy.py`: explicit field allowlist. Avoid returning
   to unrestricted traversal: an earlier full recording produced a 1.24-GB journal
   and 586 truncated graphs out of 673.
5. `src/cv_bridge/direct_hud_adapter.py`: normalized HP/info evidence, stale data
   expiry and journal-integrity barriers. Empty labels remain unknown.
6. `src/cv_bridge/direct_observation.py`: combined observation adapter, move text,
   snapshot-local native owner joins, interaction candidates and popup lifecycle.
   HUD/info/popup TTL is 1.5 seconds; UI graph TTL is 2.5 seconds.
7. `scripts/replay_direct_observations.py`: streaming combined replay and parsed
   subtitle/popup candidates. Two passes avoid loading large journals into memory.
8. `scripts/summarize_direct_reader.py`: text/event parsing, including explicit
   Choice-lock rejection handling. Its full summary loads the journal; prefer
   streaming replay for large sessions.
9. `scripts/index_direct_battle.py`: screenshot/evidence indexing with stricter
   preceding-sample pairing. Combined replay's frame-receipt observations are NOT
   atomic with the screenshot; preserve capture start/end timestamps.
10. `scripts/summarize_direct_ui_graph.py`: graph field/count inspection.
11. `scripts/compare_direct_shadow.py`: exclusive, fail-closed reviewed-frame
    comparison with optional legacy perception/OCR on the same screenshots.
12. `scripts/capture_direct_text.ps1` and `scripts/record_direct_battle.cmd`:
    bounded combined capture with reference screenshots for later offline work.

HUD polls at 500 ms; focused graphs approximately 1 second. Text changes and
dedicated popup timing poll at 100 ms. Popup timing emits changes plus a 1-second
heartbeat. Sampling is not proof that every brief event is caught.

## Verified capabilities and their limits

- Own numeric HP/max HP, opposing displayed HP percentage, damage and replacement
  observations have been captured. Stable roster/slot identity remains incomplete.
- The Team Screen Pokémon summary provides ability, item and status labels. Hidden panels retain old
  labels, and uninitialized panels can be empty: a readable label is not enough
  to establish that it belongs to the selected Pokémon or is currently visible.
- Battle subtitles can yield status changes, switches, Mega evolution, field
  changes and restrictions. These are event candidates, not a complete event feed.
- Ability/item popup text is captured directly, including opposing holders.
  Current parser does not guess a side or claim verified activation.
- Four move names and PP were matched to screenshots. Names use `MSText[]`;
  adapter withholds conflicting or missing variants rather than selecting blindly.
- Native move-owner join works when own-team panel references are populated.
  Latest battle proves they can all be null. Team index is not battle slot;
  a native address is not a permanent identity.
- Controller-active and interaction flags are available. Choice-lock evidence
  proves interactable does NOT mean legal. `enabled` stays null.
- Target names and indices are readable, but `TargetIndex` is selection state, not
  legality. Move target scope and battle-relative position groups are decoded.
  `selected_other_single` and `selected_friend_single` have reviewed
  mask-plus-occupancy selectability candidates, but complete game legality and
  other individual target scopes remain unresolved.
- Player current HP, types, zero-status, regular poison, stage values, Mega flags
  and all four move slots are typed snapshot evidence. Other positive statuses,
  non-Mega form, complete effect duration, switch/Mega legality, command readiness
  and acknowledgement need more work.
- Native-v4 live recordings populate the player-only processor joins and inline
  switch error-code capture. Only the four screen-reviewed timed-replacement codes
  have bounded semantics; the incomplete enum does not establish general positive
  legality or command readiness.

## Recordings to reuse first

All paths below are under `logs/direct_reader/`. Preserve the originals locally.

### Positive regular-poison battle: `20260913_135429_9886782d`

- 753 frames, 726 bounded UI graphs and 879 replay packets; handled interruption,
  expected detach, terminal `finished`, and no integrity failure.
- Incineroar and Milotic independently transition from native status code 0 to 4
  immediately before their parsed owned poison subtitles.
- Frames 645 and 659 screen-review Milotic in the Team Screen and Battle Screen.
- Frames 173 and 357 review Golisopod before/after Mega evolution, including its
  current type change from Bug/Water to Bug/Steel.
- Latest replay/reports: `observations_positive_status_v2.jsonl`,
  `shadow_comparison_positive_status_v2.json` (direct 27/27), and
  `shadow_comparison_current_form_types_v1.json` (direct 14/14).
- `shadow_coverage_positive_status_v1.json` reports 901/901 deduplicated positive
  player-status rows mapped, zero unmapped positive rows in this session, and
  41/41 reviewed checks across the two fixtures.
- Review specifications: `tests/fixtures/direct_reader/positive_status_review_v1.json`
  and `tests/fixtures/direct_reader/current_form_types_review_v1.json`.
- Only code 4 (`psn`) is promoted. Sleep, burn, paralysis, freeze, toxic poison,
  recovery/reset semantics, and opponent native status remain unresolved.

### Latest selected-owner and target-orientation battle: `20260912_233653_041e134d`

- 579 replay packets; clean terminal `finished`; no integrity failure.
- Frame 93 closes selected Team Screen context ownership for Kingambit (12/12).
- Frames 108, 174 and 278 establish the reversed battle-relative target-position
  orientation (25/25).
- Frames 278 and 458 establish selected-other-single occupancy/self exclusion,
  including the empty panel with stale `TargetIndex=0` (37/37).
- Latest replay: `observations_v4.jsonl`. Reports:
  `shadow_comparison_target_orientation_v1.json` and
  `shadow_comparison_target_selectability_v1.json`.
- Complete game legality, command readiness and state authority remain unresolved.

### Guarded native-v4 battle: `20260912_020931_e7ffb2dc`

- 237 frames; 212 graphs; zero graph truncation; clean duration-bound detach.
- Reviewed target masks: Blizzard frame 28 and Psychic Fangs frame 93.
- Helping Hand frame 160 verifies only the occupied ally Camerupt selectable
  despite all four `TargetIndex` values being -1 (19/19).
- Reviewed Mega path: selected Camerupt frame 150 and post-Mega mode frame 230.
- Latest replay: `observations_v5.jsonl`; reviewed report:
  `shadow_comparison_v4.json` (direct 42/42).
- Target-selectability replay/report: `observations_target_selectability_v1.jsonl`
  and `shadow_comparison_target_friend_selectability_v1.json`.
- Review specification: `tests/fixtures/direct_reader/native_v4_review_v1.json`.
- No populated v4 `SelectErrorCode[]` and no positive player status occurred.
- Quarantine native-v3 predecessor `20260912_020352_0392fc0f` from state use;
  retain only as evidence that the error-code element stride assumption was wrong.

### Guarded native-v2 battle: `20260911_212139_64277abd`

- 188 frames; 160 graphs; zero graph truncation; clean operator stop and expected
  detach. The player-only native traversal guard holds for all captured graphs.
- Reviewed frames: move menu 120, Blizzard target scope 123, Team Screen summary 129,
  turn-5 history 140, turn-4 history 143, Snow Warning popup 116 and Lum Berry
  popup 178.
- Latest replay: `observations_guarded_v5.jsonl`. Latest comparison:
  `shadow_comparison_v2.json` (direct 44/44, legacy OCR 7/11).
- Ordered-history replay/report: `observations_history_complete_v1.jsonl` and
  `shadow_comparison_history_order_completeness_v1.json` (direct 16/16).
- Review specification:
  `tests/fixtures/direct_reader/guarded_shadow_review_v1.json`.

### Latest Choice-lock and popup check: `20260911_142923_6fed3353`

- 237 screenshots; 192 graphs, maximum 223 nodes, zero truncation; 349 HUD and
  349 internal `BattleInfomationManager` samples; clean exit.
- Menu sequence 1295 / `frames/000034.png`: Final Gambit 8/8, Brave Bird 16/16,
  Close Combat 7/8, U-turn 20/20. All four interactable flags are true.
- Feedback sequence 1366 / `frames/000040.png`: "The Choice Scarf only allows
  the use of Close Combat!" Screenshot confirms it. The user did this BEFORE
  Snow Warning. DO NOT request a repeat because a later sample showed weather.
- Native team plate Pokémon references are null, so automatic move owner is
  correctly withheld. Staraptor is visible on screen, not automatically resolved.
- 180 popup snapshots; six item observations with animationPlaying=true.
  These are not six distinct activations. Two unavailable events report missing
  managers/hub near scene exit.
- `reviewed_observations.jsonl`: 261 replay packets; no detected integrity failure.
- Regression fixture: `tests/fixtures/direct_reader/choice_lock_120_reviewed.json`.

### Move names and populated native owner: `20260911_141404_e2b61e08`

- Sequence 1463 / `frames/000045.png`: player Farigiraf, Psychic Fangs 12/12,
  Hyper Voice 12/12, Helping Hand 20/20, Trick Room 7/8. Eight seconds was enough.
- 92 graphs, maximum 191 nodes, no truncation; 120 screenshots; clean exit.
- Move manager `_playerPoke` exactly matches own-team Pokémon reference for
  Farigiraf (team index 1). This verifies that join only in its populated state.
- Fixtures: `moves_120_reviewed.json`, `owned_moves_120_reviewed.json`.
- `owned_observations_v1.jsonl`: 135 packets, no detected integrity failure.

### Broad targeted battle: `20260911_112942_18955cf9`

Ignore short `20260911_112715_7a562289` at the user's request; it was an error.
The longer session already captures these previously requested cases:

- Freeze/thaw: sequences 2535/2649, frames 124/136.
  This older policy is not usable for native status decoding: the relevant graphs
  are truncated and contain no `PokemonData` nodes. No saved observation output
  contains a positive `status_code_candidate`.
- Farigiraf Sitrus Berry activation: 2618, frame 134; later item blank at 2830.
- Own Mega Camerupt: 5337; Solid Rock before at 4728, Sheer Force after at 6183.
- Choice restriction: 7057 and 8152; screenshot 487 is supporting evidence.
- Voluntary Staraptor-to-Kingambit switch: 2324/2352.
- Snow expiry 6731, Trick Room expiry 6746, Aurora Veil expiry 8498.
- Own/opposing popup examples: Staraptor Intimidate 1913 (and 5828), opposing
  Ninetales Snow Warning 1929, Kingambit Life Orb 3452, opposing Kingambit Defiant
  5848, opposing Basculegion Sitrus Berry 8406.
- Seven popup text candidates are not complete activation recall: repeated
  identical Life Orb text motivated the dedicated timing sampler.
- `observations_v2.jsonl`: 771 packets. Many original graphs truncate; use this
  recording for existing text/screenshots, not as proof of absent native fields.

### Earlier broad capture: `20260910_200240_533df810`

418 screenshots, 720 HUD/info samples each. Includes positive Vanilluxe paralysis
(frame 366), own ability/item combinations and rendered history HP transitions.
Do not repeat paralysis just to rediscover the label.

## Ordered implementation plan

### 1. Independent ownership and visibility — immediate priority

Inspect installed metadata and recorded references for owner paths through HUD,
top/move/target controllers and Team Screen summary tabs, independent of opening the
switch menu. Determine which fields exist before adding narrowly selected paths.
Do not assume that candidate paths are already valid.

Build a snapshot-level identity graph with explicit ambiguity. Then establish
side, active slot and roster identity across switches, faints, forms and scene
changes. Avoid name-only joins and address reuse across sessions. Resolve selected
Team Screen summary panel and popup ownership using native links when available.

Acceptance: both reviewed owner fixtures pass, including the previously null
team-panel case through a newly validated independent source; duplicates,
unavailable fields and transitions withhold identity. If capture lacks the source,
implement the path first, then request one short live check.

### 2. Game legality and command readiness

Inspect metadata for game-level move restrictions, target validity, switch error
codes, actor/turn state, and Mega eligibility. `_isInteractable` is explicitly
disqualified as a legal mask. An inactive controller also cannot distinguish
animation, feedback and illegal moves by itself.

Normalize restriction feedback such as Choice lock, but do not turn one rejection
into a persistent authoritative mask without actor identity and reset rules.
Reconcile PP, status restrictions and item changes with the existing legality
logic where supported; keep unavailable conditions unknown.

Acceptance: reviewed Choice-lock case cannot authorize the other three moves;
menu transitions cannot trigger commands; legal target/switch/Mega semantics have
positive and negative evidence. Request new restriction scenarios only if existing
recordings and rules leave a specific untestable gap.

### 3. Popup activation and ordered event history

Analyze the new timing stream against screenshots to distinguish retained text
from show/hide episodes. Decode animation state only with evidence. Resolve side
and slot; preserve repeated identical activations without duplicating heartbeat
samples. Timing samples alone are not events.

Decode history data identity, turn/order and content rather than only visible
rows. Scrolling old history must not replay damage or status into current state.
Merge history, subtitles, HUD transitions and popups with provenance and semantic
deduplication. Handle missing or contradictory evidence explicitly.

Acceptance: replay the broad recordings with one event per verified occurrence,
correct owner, original order, and no duplicate historical damage. Compare manual
annotations with extracted events to measure misses and false positives.

### 4. Remaining state fields

Decode current type icon values, transformed/Mega form, status/stages, field and
side effects with durations, and selected-panel identity. Separate base species
knowledge from observed current values. Do not infer current types from the dex
when transformations can change them. Ability/item names need owned observations
and loss/change semantics, including berry consumption.

Acceptance: screen-reviewed fixtures for each promoted field, plus unavailable,
stale and contradictory cases. Reuse recorded freeze/thaw, berry, Mega and expiry
examples; only request missing icon/reference evidence after reader updates.

### 5. Shadow integration and comparison

Define a typed observation contract for the existing tracker: value, owner,
timestamp, provenance, freshness and validation status. Keep raw evidence separate
from inferred state. Add an opt-in direct-reader shadow adapter without game inputs.

Compare memory and current OCR on matched screenshot windows and annotated truth.
Measure coverage, field correctness, event misses/duplicates, latency and stale
reads. OCR agreement alone is not ground truth. Use capture timestamps to avoid
misclassifying temporal mismatch as extraction error.

Acceptance: explicit per-field promotion decisions backed by replay reports;
required missing fields prevent action rather than silently filling guesses.

### 6. Lifecycle and failure validation

Test scene transitions, battle reset, emulator/game restart, disconnect, attach
failure, metadata mismatch, journal loss, object reuse and recording limits.
Record transport failure separately from an ordinarily unavailable menu.

Acceptance: no stale observation survives its lifetime or battle; no commands
after loss of required evidence; clean bounded shutdown and owned-server cleanup.
Use offline failure injection first. Ask for a restart only when a prepared live
test actually needs it.

### 7. Staged production migration

Introduce an explicit backend option, initially shadow-only. Promote verified
fields individually, then promote full direct perception once ownership, legal
actions, event tracking and lifecycle gates pass. Define any OCR fallback and
reconciliation policy explicitly; never silently merge conflicting stale state.

Validate action acknowledgement separately before enabling the existing executor
against direct state. Controlled bot operation needs an agreed test scope beyond
the current passive observation work. Keep a straightforward rollback to OCR.

## Commands and live-test protocol

Run from the repository root using the dedicated Python interpreter:

```powershell
& 'C:/LDPlayer/LDPlayer14/adb.exe' devices -l
& ./scripts/capture_direct_text.ps1 -Mode memory-battle -Seconds 240 -RecordScreens
```

For a broad manual battle, `scripts/record_direct_battle.cmd` is the existing
combined recorder (30-minute default). The preferred workflow is user-operated
self-recording; the agent does not need to be watching live. Session
`20260914_145221_4232115f` used `-Seconds 900` and hit the bound mid-battle
(Rillaboom 137 / Milotic 174 still active), so prefer the 30-minute default
for a full game.

**Self-serve live canary (logs only, no taps):**

1. LDPlayer running with root enabled, Champions already open.
2. From the repo root in PowerShell:

```powershell
cd C:\Projects\Fun\PokemonChampBot
.\scripts\record_direct_battle.cmd
```

3. Wait for `{"status": "initializing", "output": "...", "stop_file": "..."}`
   then at least one `{"status": "ready", ...}` (discovery is often ~30–45 s).
   Copy the `output` path; that is the session folder.
4. Play ranked battles as usual. The recorder does not tap or queue.
5. Stop cleanly, using the printed session folder (not the word `SESSION`):

```powershell
New-Item -ItemType File -Path .\logs\direct_reader\<folder>\stop.request
```

Or let the 30-minute bound expire. Do **not** run
`python -m src.cv_bridge.shadow_loop --live`.

Optional shorter/longer bound: `-Seconds 900` or `-Seconds 1800`.
The command with no args is already 1800 seconds.

Default battle recordings now write compact observation payloads plus
`battle.pcb.jsonl.gz` / `battle.txt`, a native-ID sidecar
(`native_ids.jsonl`, `native_id_review.json`, `unnamed_volatiles.jsonl`),
and `a6_canary.jsonl` (private A.3 clone, logs only). They do **not**
save 1 Hz PNGs or the full Frida node tables. Pass `-RecordScreens` or
`-RawJournal` only when a screenshot join or raw graph dump is required:

```powershell
.\scripts\record_direct_battle.cmd -Seconds 900 -RecordScreens -ScreenInterval 1
.\scripts\record_direct_battle.cmd -Seconds 900 -RawJournal
```

Check its parameters before overriding.
Wait for ready messages; initial discovery can take about 30 seconds. Confirm
the required stream is actually populated before requesting a UI interaction.
Record exact session, sequence and screenshot evidence. Stop an active capture
cleanly by creating `stop.request` in that session directory, or allow its bound
to expire. Inspect `summary.json`, unavailable events and exit status afterward.

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m scripts.replay_direct_observations logs/direct_reader/SESSION --output logs/direct_reader/SESSION/observations_new.jsonl
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m scripts.replay_direct_a6_canary logs/direct_reader/SESSION
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m scripts.analyze_direct_native_ids logs/direct_reader/SESSION
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest tests/test_direct_reader.py tests/test_direct_hud_adapter.py tests/test_direct_battle_recorder.py tests/test_direct_ui_graph.py tests/test_direct_observation.py tests/test_direct_shadow_review.py tests/test_direct_tracker_shadow.py tests/test_direct_shadow_coverage.py tests/test_direct_switch_audit.py tests/test_direct_tracker_ingest.py tests/test_direct_field_inference.py tests/test_direct_legality.py tests/test_direct_backend.py tests/test_direct_battle_log.py tests/test_direct_native_ids.py -q -p no:cacheprovider --basetemp "$env:TEMP/PokemonChampBot-pytest-a3-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
node --check src/cv_bridge/direct_reader_memory.js
```

For future evidence, record naturally occurring interactions and report the
session directory plus one or more key frame paths and what was happening. Back
is not a mode discriminator. Selected context ownership and forced/manual timing
are now covered, so do not deliberately repeat those interactions. The agent can
audit any naturally occurring new switch cases with:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m scripts.audit_direct_switch_evidence logs/direct_reader/SESSION --output logs/direct_reader/SESSION/switch_evidence.json
```

Live coordination is optional. Keep the whole session directory; the agent can
replay it later. Prefer `stop.request` or the duration bound, but a handled Ctrl+C
followed by expected detach and `finished` is also replay-safe. The agent must not
send inputs; the user performs all Champions interaction.

Before requesting a deliberate run, search the saved recordings and their
capture policies for the exact native field or visual case. If a new run is still
needed, state the missing field and required screen transition precisely; the
user may be able to point to an existing capture instead.

Use a fresh replay output filename: output creation is exclusive. Invoke replay
with `-m scripts...` so imports resolve. Keep pytest's temporary root outside
`vendor/direct_reader`, which holds the device-pulled metadata fixture. The prior
122-test direct-reader baseline plus five Milestone A.1, three A.1.1, three
A.1.2, three A.1.3, three A.1.4, four A.1.5, four A.1.6, four A.1.7,
four A.1.8, four A.2, and four A.3 offline regressions, plus six A.3
capture-path regressions, four A.3 status/slot regressions, two A.3
freeze/toxic regressions, three A.3 cure/MdId regressions, and the overnight
subtitle-inference / A.4-negative sketch, plus WorldData-find docs,
high-water tick-down / +3 extension, and world-graph / MdId-apply
recording work, now passes
**234 tests**. JavaScript syntax and
Python syntax validation also pass. The
reviewed native-v4 replay emits 23 deterministic, non-authoritative shadow
updates from 271 packets; two replay outputs are byte-identical. There is no
current claim of production readiness or complete state extraction.

## Suggested next task

### Milestone A.3: essential-state completeness (complete; native duration shelved)

A.3 is **complete** for the agreed scope. Status codes 1–6 and player sleep
cure are reviewed. Same-occupant faint applies from native `IsFainting` /
`hp==0`. Native Battle Screen effect rows stay **shelved** (long-term).
Session `20260914_110618_89966d2d` joined weather id 4 / MdId 28 / MdId 8.
Session `20260914_133006_3553ba26` joined weather id 1 to sun. Session
`20260914_140140_ee586b33` validated compact `battle.log` and joined ability
99 / item 158. Unknown native IDs stay fail-closed; naming the rest is not
an A.3 gate. Default journals store observations instead of 1 Hz raw graphs.
Live `memory-battle` writes `native_ids.jsonl` / `native_id_review.json` /
`unnamed_volatiles.jsonl`. Existing world-graph sessions `89966d2d`,
`3553ba26`, and `ee586b33` have those sidecars backfilled. A.2 replay stays
identity/HP.

**Deferred (not blocking):** Battle Screen duration UI; naming Pokémon
volatiles 49/56/66/5/15 (logged with effect + subtitle + world context);
inferred weather apply (default-off); opponent `PokemonData` internals;
popup-to-Pokémon ownership.

### Milestone A.4: legality negative sketch (complete); positive masks → B

A.4 is **complete** as a packet-local fail-closed **negative sketch**:
reviewed zero-PP, Choice-lock false rows, unreviewed switch errors, unknown
native field/volatile IDs, and fainted move owners / switch rows from native
fainting/`hp==0`. Rows do not persist across packets.

**Deferred to Milestone B:** `command_ready=true`, complete positive
move/target/switch/Mega masks, persistent legality, Choice-lock remaining-move
identity, widget interactability as a legal mask, taps / acknowledgement.

### Milestone A.5: operational backend and failover (complete, no taps)

A.5 is **complete** for the agreed no-tap scope. ShadowLoop does **not**
attach Frida. `scripts/record_direct_battle.ps1` owns the attach; ShadowLoop
follows that session's growing `events.jsonl`.

Modes:

- `ocr` — production OCR only.
- `direct-shadow` — OCR stays production (`policy_tracker is self.tracker`);
  the private clone follows the journal for diagnostics.
- `direct-primary-no-input` — policy tensors come from the private clone;
  OCR stays diagnostic and is never blended.

Failover latches OCR and discards the clone. It never copies clone species
onto `self.tracker`, never enables taps, and never re-attaches. Triggers
are reader death and journal health: `error`, `integrity_failed`,
`interrupted`, `operator_stop`, host/agent errors, overflow, sequence gap,
failed `finished`, unexpected `detached`, clean session end, unreadable /
corrupt / truncated journal, and follow-stale after the first row. Missing
world graphs (`battle_world_graph_unavailable`) skip tensors
(`skipped: direct_fail_closed`) and do **not** roll the backend back to OCR.

Start / stop / recovery (user can test later with a new recording):

```powershell
# Terminal 1 — Frida recorder owns the attach
.\scripts\record_direct_battle.ps1

# Terminal 2 — no taps; pass the session dir the recorder printed.
# The events.jsonl file may not exist yet.
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m src.cv_bridge.shadow_loop --perception-backend direct-primary-no-input --follow-direct-journal logs/direct_reader/SESSION --no-policy
```

Dual-path (OCR production + clone ingest):

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m src.cv_bridge.shadow_loop --perception-backend direct-shadow --follow-direct-journal logs/direct_reader/SESSION --no-policy
```

Stop the recorder with `New-Item -ItemType File -Path .\logs\direct_reader\SESSION\stop.request`.
ShadowLoop then failovers to OCR (`direct_failover.json` beside the journal)
and keeps taps off. Ctrl+C stops ShadowLoop. Recovery is a new recorder
session plus a new `--follow-direct-journal` path; do not reuse a latched
loop. `--follow-direct-journal` cannot combine with `--live` or
`--direct-journal`. `--direct-journal` remains the offline A.6 replay
(immediate return, no loop).

Follow writes `shadowloop_direct_follow.jsonl` in the session directory.
Offline replay still writes `shadowloop_direct_policy.jsonl`.

### Milestone A.6: memory-primary canary (complete, logs only)

Live sessions `20260914_145221_4232115f` (15-minute bound, mid-battle) and
`20260914_151945_43fe7ef9` (forfeit, clean `stop.request`) were the first
canaries. Two later full recordings, both clean `exit_code=0` /
`stop.request`, are the current evidence:

- `20260914_165150_f1850ab2` (953 applies): opponent Grimmsnarl Light Screen
  uniquely joins side MdId **2** (`Light Screen made the opposing side
  stronger against special moves!`, ex_kind 113). Opposing Tailwind still
  applies. Reflect MdId **3** first appears later beside Light Screen with a
  clock subtitle; do not name it. Player volatiles 56/66 again overlap
  Protect. No player faint.
- `20260914_170533_118e0ca6` (2531 applies): live player KOs. Subtitles
  “Milotic fainted!” / “Incineroar fainted!” / “Golisopod fainted!” (seq
  4880 / 7511 / 8722). Offline replay now lists all three in
  `party_fainted`. Idle native `hp==0` now **vacates** the living zombie slot
  instead of leaving Golisopod at 163 HP. World graphs were
  `ambiguous_battle_user_data` for most of the match (Trick Room / sun never
  applied). World MdId **24** (with grassy 28, remaining 1) is not uniquely
  Trick Room; leave unnamed.

Replay the private-clone canary with:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m scripts.replay_direct_a6_canary logs/direct_reader/SESSION
```

Replay the same journal through ShadowLoop (no taps, no ADB) with:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m scripts.replay_direct_shadow_loop logs/direct_reader/SESSION
```

That writes `shadowloop_direct_policy.jsonl` plus a `.summary.json`. Equivalent
CLI: `python -m src.cv_bridge.shadow_loop --perception-backend direct-primary-no-input --direct-journal logs/direct_reader/SESSION`. `--direct-journal` cannot be combined with `--live`.

Verified 2026-09-14:

- `20260914_165150_f1850ab2`: 956 applies, 20 `(39, 25)` policy rows, 632
  fail-closed (`world_graph_unavailable`), `taps_enabled=false`. Light Screen
  / Tailwind remain on the clone when a policy row is emitted.
- `20260914_170533_118e0ca6`: 2557 applies, 33 policy rows, 810 fail-closed
  (`world_graph_unavailable` only). Empty-slot vacate cleared
  `stale_active_faint:a/b`. `taps_enabled=false`.

Live `a6_canary.jsonl` hashes from earlier schema versions will not match a
current replay. Taps stay off. Subtitle-gated `replay_direct_observations`
reports `clean_shutdown` but does **not** apply tracker state (0 shadow
applies); the A.6 canary path that consumes every UI/world graph is the one
that applies identity/HP/field. ShadowLoop policy logging samples UI/world
graph events only and skips tensors while world graphs are unavailable.

A.6 is **complete** for the agreed logs-only scope. OCR stays diagnostic and
is never blended. Live Frida is not attached to the ShadowLoop process; do
not run `shadow_loop --live`. Remaining gaps (first-scan
`ambiguous_battle_user_data` when no unique `BattleUserData` was ever held;
that bucket is now split (`battle_user_candidates_implausible` /
`battle_user_candidates_ambiguous` / `world_root_pending`). The owned
`BattleLocalUserData` pointer is the first-scan path. Historical journals keep
the legacy reason. Remaining unnamed MdIds (Reflect / Trick Room / volatiles
49/56/66/5/15) stay fail-closed rather than silent. Later leftover scans now
**keep** the last unique pointer
while it is still alive (`battle_world_graph_root_retained`). Broader suite 2026-09-14:
**1433 passed, 16 failed, 10 skipped**; the 16 failures are OCR CLAMS /
Showdown pin / league roster / context audit / OCR tracker log fixtures, not
`test_direct_*`.

Canary rows also store field weather/terrain and a compact policy digest
(`observation_sha256`, mask true-counts) so memory-primary decisions are
log-inspectable without dumping the full `(39, 25)` tensor every packet.

The next user-facing stop is a separate ask for Milestone B taps.
Compact `battle.log` without PNGs is already validated on
`20260914_140140_ee586b33`.

### Milestone A.3 offline reinforcement (completed)

- Added opt-in policy `a3-player-active-native-state-v1`; the A.2 identity/HP
  policy remains the replay default.
- After the complete A.2 owner/freshness gate, the opt-in policy can apply only
  screen-reviewed player-active `none`/`par`/`frz`/`brn`/`psn`/`tox`/`slp`, all
  seven native stat stages with exact keys and values in `[-6, 6]`, and native
  Mega bool to the private tracker.
- Unknown status codes, incomplete/out-of-range stages, stale values and owner
  mismatches remain explicit `shadow_withheld_fields`. Independent reviewed
  fields may update the private clone without converting unknown fields to
  defaults.
- Current types remain typed evidence because the `(39, 25)` contract has no
  current-type field. History, unverified subtitles and popup candidates are
  tested not to mutate weather, ability, item or reveal state.
- Four regressions raise the focused gate to **163 tests**. JavaScript/Python
  syntax and lints pass; formal review found no bugs.

### Milestone A.3 capture paths (offline, 2026-09-13)

- Player HUD only: `HeadUpDisplayManager._playerheadUpDisplayItems` and
  `HeadUpItemBase._pokemon` are captured; `_enemyheadUpDisplayItems` is omitted.
  Observation emits `hud_player_pokemon_candidates` with `battle_slot` null.
  The HUD sampler records a player-only `pokemonObject` and rejects enemy refs.
- Field-effect path: `SubAnnounceManager._infomationSub`, `InfomationSub`
  title/turn/side flags, ContentSelectModule content array,
  `BattleInfomationItem`, and `.EffectData` duration fields. Banner/item
  candidates stay non-authoritative; `selected_effect_title`/`turns` remain null.
- `SubAnnounceItem` has no `PokemonData` field; popup holder joins stay null.
- `PokemonStatusCondition` metadata default-value bytes (Freeze=4, Poison=8)
  are recorded in `pokemon_status_condition_metadata_v1.json` and are **not**
  used to name `PokemonData.StatusCondition` codes.
- Six regressions raise the focused gate to **169 tests**.

### Milestone A.3 status/slot review (session `20260913_222929_da6b9ca2`)

User recording, 389 frames / 369 graphs, zero truncated, build 1.2.0 / 3762,
`control_enabled=false`. Stopped with Ctrl+C (`exit_code=130`); replay
classifies `terminal_health=integrity_lost` / `unsuccessful_finish` because
A.1.8 requires `exit_code==0`. Battle packets before finish are usable
(`synthetic_integrity_boundaries: 0`, 404 UI packets). Prefer `stop.request`
next time.

Replay: `observations_a3_v2.jsonl` (v1 predates the 1/3/6 status map). Review
fixture `a3_status_slot_review_v1.json` passes against v2. HUD object-identity
continuity raises complete active-slot packets from 16 to 62.

Promoted from this session:

- Status code 1 = `par` (Rillaboom Team Screen plus Battle Screen 177
  `Paralyzed`; also target 202 and team 350).
- Status code 3 = `brn` (Kingambit Team Screen 129 plus Battle Screen 276/366
  `Burned`).
- Status code 6 = `slp` (Golisopod Team Screen 350 plus Battle Screen 361–363
  `Asleep`).
- Frame 202 is a valid A/B lock: A=`Rillaboom` `0x709eacd66d80`,
  B=`Kingambit` `0x709eacd66b40`. Frame 203 HUD exposes the same objects with
  `battle_slot` null. Frame 292 re-locks A=`Golisopod` `0x709eacd5b000`,
  B=`Kingambit`. HUD index is not independently A/B; join by object identity.

Still missing after this recording were freeze, toxic, faint semantics,
and native duration rows.

### Milestone A.3 freeze/toxic/mega review (session `20260913_230154_ac4b01d4`)

Clean operator stop: `ready=true`, `failed=false`, `exit_code=0`,
`operator_stop` → expected `detached` → `finished`. Replay
`observations_a3_v1.jsonl` then `observations_a3_v2.jsonl` after the 2/5
status map. `terminal_health=clean_shutdown`. 677 frames, 597 graphs,
`synthetic_integrity_boundaries: 0`.

Promoted:

- Status code 2 = `frz` (Incineroar Team Screen 244; subtitles "was frozen
  solid" / "is frozen solid"). No Incineroar Battle Screen `Frozen` label.
- Status code 5 = `tox` (player Milotic Team Screen 454 plus Battle Screen
  462 `Badly Poisoned`). This is Milotic, not Incineroar.
- Fainting is `IsFainting` plus `hp==0`. Frame 317 Incineroar is fainted and
  still carries freeze code 2. Do not map a fainting enum code.
- Mega ability IDs: Golisopod 194 → 181, `LastAbilityMdId=194`, item 2645
  unchanged, types `bug/water` → `bug/steel`. Names stay evidence-only.
- Consumed item: `20260913_154305_704ca1cb` frame 259 Incineroar `ItemMdId=0`
  matches the empty held-item slot.

Not promoted:

- Opponent sleep/wake (189 / later subtitle) — opponent native internals stay
  opaque.
- History/subtitle weather ("It started to snow!", Snow 5/5 on 096). Frames
  087/096 still have zero `BattleInfomationItem` nodes and a closed
  `InfomationSub`. Native remaining turns stay unread. Subtitle inference
  may emit `snowscape` evidence; it does not decrement from history and
  does not apply to the private tracker unless opted in.
- Player-owned status after cure (closed by `20260913_233552_ed40e55d`).

### Milestone A.3 sleep-cure review (session `20260913_233552_ed40e55d`)

Clean operator stop and `clean_shutdown` replay
`observations_a3_v1.jsonl`. Same Kingambit object `0x70a163f2e6c0`:

- Team 109 / Battle Screen 118: code 6 / `slp` / `Asleep`
- Team 189 / Battle Screen 196: code 0 / `none` / no condition text
- Subtitle “Kingambit woke up!”

A.3 apply clears private-tracker status on that 6→0 transition.

Duration hunt on saved Snow Battle Screen 096: graph has
`BattleInfomationEffectList` (`_descText`, `_poke` only), closed
`InfomationSub`, and `ContentSelectModule` `_maxIndex=-1` whose
`_contentArray` is the same object as `_displayParam`. Zero
`BattleInfomationItem` / `.EffectData` nodes. This cannot be resolved
offline.

MdId accumulation started in `champions_mdid_review_v1.json`
(`promotion: false`).

Popup ownership inspection is complete: `SubAnnounceItem` has `_controller`,
text, `ItemIcon`, `PokemonIcon`, and **no** `PokemonData` back-reference.
Live runtime `FieldInfo` evidence from session `20260920_201500_e6740439`
proves both icon fields are `UnityEngine.UI.Image` references; the similarly
named `.PokemonIcon` metadata class is unrelated. The false inline form/gender
decoder has been removed. Do not request a popup-holder or popup-form capture.
Opponent native state stays opaque. Do not repeat Choice lock, selected
context ownership, regular poison code 4, or reviewed par/brn/slp.

### Milestone A.2: private tracker application and comparison (completed)

- The private tracker uses field policy
  `a2-player-active-identity-hp-v1`. Only player active species identity, exact
  HP and max HP are applied. Owner scope, typed availability, field freshness
  and contradiction checks fail closed; all other direct fields remain evidence.
- The reviewed replay applies 23 packets and 46 values for each of the three
  approved fields. Three screenshot-annotated target frames pass 21/21 tracker
  checks and produce exact `(39, 25)` policy tensors and masks.
- Independent OCR on those target overlays passes 3/21 tracker checks and differs
  from annotated truth in 74, 60 and 60 tensor values. OCR disagreement remains
  independent diagnostics and cannot be blended into direct state.
- Four A.2 regressions raise the direct gate to **159 tests**. Syntax and lint
  checks pass, and formal review found no bugs.
- Two A.2 replay outputs are byte-identical with SHA-256
  `e5a340908bbaa41ef2e2684b7b833bca1c1c53f6e461a5e88d4d710cbf5a2494`;
  terminal health remains `clean_shutdown` with 271 packets and 23 private
  applications.

The implementation remains shadow-only: `tracker_apply_authorized=false`,
`state_authority=false`, `command_ready=false`, and taps remain disabled.

### Milestone A.1.8: unconditional corruption and immutable root cause (completed)

- Parser-detected corruption for every record kind, including stale lifecycle
  records, now uses unconditional `poison_integrity()` and is not consumed
  through normal causal lifecycle handling.
- The resolver preserves its first integrity failure within each reset epoch.
  Replay likewise preserves the initiating root cause while retaining later
  failure observations separately from terminal-health severity.
- Successful finish requires `type(exit_code) is int` and `exit_code == 0`;
  booleans and floating-point zero are rejected.
- Four regressions cover every corrupt lifecycle kind, specific then generic
  poison, unexpected detach followed by later integrity evidence, and false/float
  zero exit codes.
- The direct gate passes **155 tests**. Two fresh reviewed replay outputs are
  byte-identical with SHA-256
  `038239587282b153753fe04cc9dfc0fcecde40c485a5da6d593bea9eb61dc247`;
  both report 271 packets, 23 private non-authoritative applications and
  `clean_shutdown`.

### Milestone A.1.7: absorbing integrity boundary (completed)

- Metadata mismatch follows the same safety-event causal rule as terminal and
  explicit integrity packets, so a newer sequence at equal quarantine time
  poisons the resolver instead of being rejected as stale roster evidence.
- Parser-detected corruption uses a dedicated `poison_integrity` operation.
  The corrupt sequence and timestamp remain raw provenance, but they cannot
  lower or otherwise participate in resolver causal high-water marks.
- The recorder's successful-finish contract now requires `ready: true`,
  `failed: false`, and `exit_code: 0`.
- Integrity loss is absorbing in replay. Later expected detach/finish records
  remain visible but cannot replace the terminal failure outcome or its
  preserved reason. The four A.1.7 regressions cover metadata mismatch,
  post-commit corruption, not-ready finish, and integrity followed by normal
  shutdown.
- The direct gate now passes **151 tests**. The reviewed replay remains at 271
  packets with exactly 23 non-authoritative applications, truthful
  `clean_shutdown` health, and byte-identical repeated output.

The implementation remains shadow-only: `tracker_apply_authorized=false`,
`state_authority=false`, `command_ready=false`, and taps remain disabled.
A.2 subsequently completed; A.3 remains the current blocked gate above.

### Milestone A.1.6: terminal-state machine closure (completed)

- Committed and quarantined causal comparisons are centralized. Lifecycle
  packets can accept a newer sequence at equal causal time, while roster
  corroboration retains strict sequence-and-source-time ordering.
- Replay models terminal health as an ordered state machine. `clean_shutdown`
  requires the final accepted lifecycle outcome to be a recorder-contract
  success (`ready: true`, `failed: false`, `exit_code: 0`); later detach/stop/interruption
  records downgrade health, and unsuccessful finishes remain integrity loss.
- Integrity detected by the observation adapter on an ordinary record emits a
  synthetic `integrity_failed` packet through the typed ingest contract, with
  the originating journal kind retained for downstream diagnostics.
- Equal-time/newer-sequence detach, finish-then-detach, unsuccessful finish,
  and ordinary-record synthetic poison regressions are covered. The direct
  gate now passes **151 tests**, and the reviewed replay remains at 271 packets
  with exactly 23 non-authoritative applications, `clean_shutdown` health, and
  byte-identical repeated output.

The implementation remains shadow-only: `tracker_apply_authorized=false`,
`state_authority=false`, `command_ready=false`, and taps remain disabled.
A.2 subsequently completed; this historical section is retained for provenance.

### Milestone A.1.5: fail-closed lifecycle replay closure (completed)

- Candidate resolution runs on an isolated working resolver and commits only
  after a complete candidate passes validation. Rejected unavailable active HP,
  identity, and fainting packets cannot leak active-slot mappings.
- Quarantined same-scene roster fingerprints require strictly increasing
  sequence and source time before replacement. Simultaneous scene/root changes
  create one generation boundary.
- Non-increasing sequence, timestamp, and mixed-order packets are discarded
  without lowering quarantine high-water marks. Returning to the established
  roster clears quarantine safely.
- A global sequence/source-time gate now runs before roster or scene evidence;
  stale established-roster packets cannot bypass quarantine. Valid recovery
  updates resolver state even when no complete tracker candidate is available.
  Decreasing scene generations are rejected and require a new adapter/session
  epoch for genuine restarts.
- Causal validation now precedes metadata, integrity, terminal, scene, roster,
  and active-slot mutation. Stale detach/integrity markers cannot poison a
  newer established resolver, and sequence-less packets fail closed without
  changing identity or lifecycle state.
- Each resolver reset advances a monotonic lifecycle epoch. The epoch is
  included in battle identity keys, raw/typed ingest provenance, and shadow
  candidates, so identical scene/roster state across restarts cannot collide.
- A validated metadata mismatch now persists as resolver poison on the real
  state. Same-sequence or later packets cannot recover until an explicit reset
  creates a new validated lifecycle epoch.
- Lifecycle packets are checked against both committed and quarantined causal
  high-water marks before integrity or terminal poisoning.
- Offline replay emits detach, interruption, operator-stop, finish, and
  integrity/error records through typed ingest in journal order. Terminal health
  distinguishes `clean_shutdown`, `incomplete`, and `integrity_lost` journals.
- The private `LiveBattleTracker` shadow resets on every committed identity or
  generation change. Live ingestion uses the current monotonic clock unless
  `clock_mode="replay"` is explicitly selected.
- Cross-battle leakage, rejected-packet follow-up contamination, out-of-order
  corroboration, boundary coalescing, stale recovery, no-candidate recovery,
  decreasing scene evidence, stale lifecycle packets, sequence-less packets,
  metadata mismatch poison, pending lifecycle floors, reset identity
  separation, replay truncation/clean shutdown health, replay determinism, and
  the reviewed recording are covered offline. No new Champions recording is
  required.

The implementation remains shadow-only: `tracker_apply_authorized=false`,
`state_authority=false`, `command_ready=false`, and taps remain disabled.
The next review gate is Milestone A.2, per-field tracker shadow application and
direct-versus-OCR comparison; keep A.2 paused pending review and do not begin
automated control.

### Milestone A: memory-primary perception, taps disabled

1. Define the typed adapter-to-`LiveBattleTracker` ingest contract for values,
   owner, battle/roster/slot identity, source time, freshness, provenance and
   unavailable/contradictory evidence. Keep raw evidence separate from inferred
   tracker state and keep `tracker_apply_authorized=false` during development.
2. Complete the stateful identity resolver across ordinary command screens,
   switches, faints, replacements, Mega/form changes, scene changes and address
   reuse. The current two-slot map is complete only on reviewed target screens;
   do not persist it elsewhere without a validated transition rule.
3. Feed saved recordings through a no-input tracker shadow adapter. Prove that
   ordered history cannot replay old events, popup heartbeat/fades do not
   duplicate activations, and missing/contradictory required evidence fails
   closed. Promote fields individually rather than setting global authority.
4. Run matched direct-versus-screenshot/OCR shadow comparisons. Report per-field
   truth-backed accuracy, availability, freshness, event misses/duplicates and
   disagreements. Define the minimum essential state for policy inference;
   unmapped rare statuses/effects may remain unknown only if that unknown blocks
   affected decisions safely.
5. Validate lifecycle and recovery with offline fault injection first: battle and
   scene reset, stale TTL expiry, truncated/corrupt journal, object reuse, attach
   loss and metadata mismatch. Request a deliberate emulator/game restart or
   disconnect recording only for a prepared gap that cannot be simulated.
6. Add an explicit backend setting with `ocr`, `direct-shadow` and
   `direct-primary-no-input` modes. In the first memory-primary canary, direct
   observations drive tracker/policy decisions only for logging; taps stay
   disabled. OCR remains independent shadow diagnostics and the immediate
   rollback backend. Never silently blend conflicting stale values.

Milestone A is complete only when essential-field gates and lifecycle tests pass,
memory-primary decisions remain deterministic under replay, stale/unknown data
blocks inference as designed, and switching the backend to OCR restores the old
path without changing saved state or action code.

### Milestone B: memory-authoritative automated control, separate approval

Resolve actor/turn command readiness, complete legal move/target/switch/Mega
masks with positive and negative evidence, and action acknowledgement/reset
semantics. `_isInteractable`, `TargetIndex` and the four reviewed switch error
codes are insufficient by themselves. Controlled taps require a separately
agreed live-test scope; the current work remains passive.

Continue inspecting existing recordings. Context-menu ownership, Choice lock,
regular poison code 4, and reviewed par/brn/slp are closed; do not repeat
those captures. Popup holder identity cannot be joined from `SubAnnounceItem`.
Native Battle Screen effect rows and complete positive legality remain
bounded future gaps (B), not A.3/A.4 blockers.

## End-to-end roadmap and pass-off definition

Use these gates in order. Passing unit tests alone does not promote authority.

1. **A.1.8 ingest closure (complete):** the four corruption/provenance findings
   are closed with deterministic replay and all authority blockers preserved.
2. **A.2 tracker shadow application (complete):** apply individually approved fields to a
   private `LiveBattleTracker`, never the production tracker. Define per-field
   owner, freshness, confidence/unavailable behavior and reset semantics. Compare
   resulting tracker states and `(39, 25)` policy inputs with annotated truth and
   the independent OCR pipeline.
3. **A.3 essential-state completeness (complete; native duration shelved):** HUD
   object-identity can now confirm or singly replace a previous target A/B lock
   on top/move screens. Owned popup activations remain a metadata dead end.
   Reviewed ability/item names and reviewed native weather/terrain/Tailwind
   apply on the A.3 private clone. A.2 replay stays identity/HP. Subtitle
   tick-down remains the fallback for unreviewed field effects. Unknown native
   weather, world/side, and player-volatile MdIds add legality blockers and
   A.3 ingest withheld fields rather than silently treating the clone as clear.
   Remaining unnamed MdIds are logged in `native_ids.jsonl` /
   `unnamed_volatiles.jsonl` for later offline joins. Same-occupant faint
   applies from `IsFainting` / `hp==0`. Deferred long-term: Battle Screen
   duration UI, volatile **name** decode, inferred weather apply, opponent
   internals.
4. **A.4 legality negative sketch (complete); command readiness → B:** a
   fail-closed negative sketch aggregates reviewed zero-PP, choice-lock false
   rows, limited switch-error negatives, and native fainted owners/switch rows.
   Those rows are packet-local and do not persist. It does not produce a
   complete mask or set `command_ready`. Do not substitute widget
   interactability, `TargetIndex`, or the incomplete switch-error enum.
   Positive masks, persistence, and taps are Milestone B.
5. **A.5 operational backend and failover (complete, no taps):** explicit
   `ocr`, `direct-shadow` and `direct-primary-no-input` modes. Direct/OCR
   conflicts fail closed to unavailable. OCR rollback does not persist direct
   state. Direct backends cannot enable taps. Live ShadowLoop follows a
   recorder-owned `events.jsonl` (`--follow-direct-journal`); it does not
   attach Frida. Reader death latches OCR. Missing world graphs skip tensors
   and do not failover the backend. `--follow-direct-journal` cannot combine
   with `--live`.
6. **A.6 memory-primary canary (complete, logs only):** `record_direct_battle`
   writes `a6_canary.jsonl` from the private A.3 clone while the user plays.
   Offline `scripts/replay_direct_a6_canary.py` rebuilds that file.
   `scripts/replay_direct_shadow_loop.py` replays the same journal through
   ShadowLoop `direct-primary-no-input` and writes `shadowloop_direct_policy.jsonl`
   (`(39, 25)` tensors or `skipped: direct_fail_closed`). OCR stays diagnostic.
   Live sessions `20260914_165150_f1850ab2` and `20260914_170533_118e0ca6`
   are clean `stop.request` recordings; the latter is live player-KO
   confirmation. Idle native faint now vacates the zombie slot instead of
   ending on `stale_active_faint:b`. Taps stay
   off. Do not run `shadow_loop --live`. `--direct-journal` cannot combine
   with `--live`. The broader suite is **1433/16**; those 16 failures are
   classified unrelated (OCR CLAMS, Showdown pin, league roster, context
   audit, OCR tracker logs).
7. **A.6.1 live-follow safety and helper ingress (offline complete; live
   validation pending):** live follow evaluates with the consumption clock;
   captured timestamps are replay-only. Integrity/causal poison invalidates the
   clone and skips tensors. Missing/placeholder journals fail startup instead of
   staying on direct-primary. `--no-policy` does not bind the live-team
   manifest. Drain scans the whole terminal burst and keeps the worst failover.
   OCR/direct identity conflicts are fail-closed. `scripts/run_battle_helper.py
   --direct-journal` replays helper packets that require `source_time_ns` and
   cannot construct the tap executor. Empty `them`, unresolved player slots, and
   world-pending packets stay HP-only; the helper does not invent opponents or
   field `a`/`b`. Unapplied clone rows still emit helper packets so the HUD can
   show observed player HP. Live follow keeps the last
   helper envelope while the journal is growing and disconnects on integrity,
   sequence regression, startup timeout, or journal stale. One later live session
   must still prove correct-session startup, live-clock expiration, reader-death
   fallback, dual-shadow operation, helper disconnect, and zero taps. Autonomous
   play remains Milestone B.
8. **B controlled automation:** only with separate user approval, validate action
   acknowledgement and timeout/recovery semantics, then enable the existing tap
   executor in a narrowly scoped canary. Any loss of required state, legality,
   readiness, acknowledgement or reader health must suppress further inputs and
   permit immediate OCR rollback.

The direct reader is ready for user pass-off only when the selected production
mode has a documented start/stop/recovery runbook, version/hash checks, health and
decision logs, replayable evidence, backend rollback, and a full-battle validation
report. Memory-primary perception can be passed off after A.5 follow + A.6
logs with taps disabled; fully automated pass-off additionally requires B and
explicit user authorization.
