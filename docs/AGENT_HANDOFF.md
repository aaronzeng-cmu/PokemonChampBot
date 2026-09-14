# Agent handoff — PokemonChampBot

**Last updated:** 2026-09-13

The active effort is the passive direct-memory reader for Pokémon Champions.
Read [DIRECT_READER_HANDOFF.md](DIRECT_READER_HANDOFF.md) for the current evidence,
run commands, safety constraints, and ordered implementation plan. It is the
authoritative continuation document.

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
  codes remain unknown. The reviewed comparison passes 27/27. The same recording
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

Focused direct-reader regression result at handoff: **163 passed** (the prior
122-test direct-reader baseline plus five A.1, three A.1.1, three A.1.2, three
A.1.3, three A.1.4, four A.1.5, four A.1.6, four A.1.7, and four
A.1.8 regressions, plus four A.2 and four A.3 offline regressions), plus
JavaScript and Python syntax validation. The reviewed
native-v4 replay remains deterministic with 23 non-authoritative shadow
updates. The installed metadata fixture is restored and validated.
The last reported broader repository run had 1,156 passing and 16 failures
outside the direct-reader migration surface; preserve that as a baseline and
reclassify each failure before the memory-primary canary.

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

Milestone A.3's safe offline reinforcement is complete and passed review with no
findings, but the milestone itself is **not complete**. An opt-in
`a3-player-active-native-state-v1` policy applies only reviewed player-active
`none`/`psn`, all seven bounded stat stages and native Mega state to the private
tracker after the A.2 identity/HP gate. Unknown status codes, incomplete stages,
stale evidence and owner mismatches are retained as withheld fields. Current
types remain evidence-only because the 25-field policy tensor has no type field.
History, unverified subtitle events and popup candidates are explicitly tested
not to mutate tracker state. The A.2 policy remains the replay default.

Do not start A.4. A.3 still lacks stable slots outside target/top/move carry,
owned popup activation, the remaining status enum, selected ability/item
lifecycle, and native field/side-effect duration semantics. Saved recordings
were searched; completing those gaps requires prepared Champions evidence:

1. For field durations, capture a known weather, terrain, Trick Room, Tailwind
   or screen effect; open **Battle Info → Battle Screen** with the effect list
   visible, then close it, advance one turn, and reopen it. The missing native
   values are `BattleInfomationItem._turnText`, `EffectData`, index and param.
2. For statuses, capture a player-owned Pokémon with burn, paralysis, sleep,
   freeze or toxic poison selected in the **Team Screen** and **Battle Screen**,
   then the same owner after cure/recovery. The missing value is the
   `PokemonData.StatusCondition` code-to-state/reset mapping. The older
   freeze/thaw window is unusable because its graphs are truncated.
3. For slot continuity, establish A/B on a target-selection screen, then record
   the transition through **Team Screen / Switch in** back to a command screen
   before another target screen. Existing evidence intentionally does not carry
   battle slots through that transition.

Popup-to-`PokemonData` ownership and opponent native state need metadata/policy
work before requesting another capture. Do not repeat Choice lock, selected
context ownership or regular poison code 4.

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
and taps disabled. A.3 should continue field-by-field from saved recordings.
The remaining prepared recording needs and exact transitions are listed above;
do not start A.4 until they are resolved.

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
ownership and regular poison code 4 are closed; do not request either capture
again. Other positive status codes remain unmapped, and the older freeze/thaw
window has truncated graphs with zero `PokemonData` nodes. Do not repeat the
Choice lock experiment. Do not start the bot or send game inputs.

Terminology clarification: Battle Info contains both the Team Screen and the
weather/field Battle Screen. The Team Screen is the roster plus optional Pokémon
summary. Back can appear even when it was entered from the Pokémon command, then
be replaced by Switch in / Cancel after a legal row is chosen. Do not infer entry
route, read-only state, or legality from Back or `_changeOverView` alone.

## Parallel work: manual battle helper (offline core landed 2026-09-13)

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
- **Tests.** 152 passing (`python -m pytest tests/test_battle_helper_*.py -q`).
  Engine-backed tests skip cleanly without Node or the pinned checkout.
- **Commands.** `python scripts/run_battle_helper.py --spec <file>`,
  `--replay <file> --all`, `python scripts/refresh_battle_helper_data.py --all`,
  `python scripts/fetch_champions_battle_data.py --limit 80`,
  `python scripts/battle_helper_engine_spike.py --report`.

Biggest open gap: nothing has yet been checked against a nature-affected invested
stat or a real in-game damage event. The engine matches Showdown's Champions
implementation exactly and the zero-investment stat baseline matches in-game values,
but neither is proof of in-game accuracy for a full set. There is also no UI
(PySide6 is not installed) and no evidence-based inference. The in-game data's season
code (`M6`) is recorded as *not* confirmed to correspond to Regulation M-C; pass
`--regulation-confirmed MC` to the fetcher once that is verified.

`DirectStreamSnapshotAdapter` is written against the published shadow contract and
fails closed on stale, regressed or integrity-lost packets. It must be revalidated
against the real stream when the migration reaches its completion gate; the
direct-reader continuation above remains the active priority for that work.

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
