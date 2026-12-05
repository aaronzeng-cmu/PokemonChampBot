# Illusion repair and P3b admission foundation

2026-10-11. Milestone review checkpoint requested by the user. The Illusion
finding in `P3_REVIEW.md` is fixed. The data, state and admission foundation
from work package 1 of `P3_TRAINING_ADMISSION_PLAN.md` is executable.
**Training admission is still incomplete: zero real teams are admitted to native
battle stepping.** This checkpoint does not finish P3b or broad P3.

These schemas, numeric IDs, cohort choices and chance/diagnostic settings are
project designs. They are not disclosed mikumiku37 implementation details.
No policy was trained or evaluated for strength. The existing search and P3a
engine remain foundations; neither establishes performance replication.

## Illusion correction

`scripts/selfplay_knowledge.js` now journals identity-specific public evidence
by appearance and event index. On `replace`, it reassigns only the corrected
entry's move, item and ability evidence, then rebuilds both identities. Zoroark
retains Nasty Plot and its consumed Focus Sash. The real Basculegion does not
inherit either. Earlier genuine teammate moves/items/abilities remain known.
HP/status/stages/volatiles still transfer from the active appearance; prior
genuine teammate battle knowledge is retained separately. Raw public events
are immutable and correction links record the transferred event indices.

The exact legal review sequence passes for both player orientations in CTS/OTS.
Four additional cases use a real earlier Basculegion entry/Aqua Jet and explicitly
labelled public item/ability fixtures; four more cover earlier slotless bench
revelations. They exercise prior Choice Scarf and
Adaptability knowledge, current-appearance Illusion evidence, the damaging reveal,
later genuine Basculegion entry and snapshots before/after reveal. The frozen
old oracle fails the consumed-Sash assertion in the new regression.

`player-knowledge-v2` makes this change explicit. The current trusted restore
rejects v1 knowledge before mutation; historical replay requires the original
frozen oracle. Outer observation/request schemas retain their prior names.
The new P2 release is `tmp/selfplay-p2-reference-08/run-manifest.json`, envelope
`79e409be012eba17cecfa74320f1179387754d5a4a54fbef86907a2159e429fd`.
Run 05 records a fixture-runner circular-import failure; it was fixed by passing
the existing helpers explicitly. Runs 06 and 07 are distinct immutable releases;
07 adds the current-appearance ability regression; 08 preserves earlier slotless
bench evidence and independent brought knowledge too. Run 04 and the original P3a
campaign were not rewritten.

## Executable admission work

- `TrainingCorpus` validates the corpus hash/schema, source bytes, persistent
  seals, donors, semantic IDs and regulation before projecting runtime sets.
  It preserves source slot order, original move order, all points/IVs, nature,
  gender, level, species, item and ability. Provenance remains in separate bound
  records. Unknown mechanic fields and invalid move-order contracts reject.
- `build_selfplay_general.py` exports canonical numeric IDs and static metadata
  from the pinned Dex and freezes the selected cohort before reference outcomes.
  Historical typed Hidden Power aliases share a canonical effect ID; legacy Bird
  type metadata is represented explicitly. Neither data-table inclusion nor
  initialization certifies legality or native battle mechanics.
- `tools/selfplay_general/lib.rs` and `GeneralRosterPool` implement independent
  Rust roster initialization with four move/PP slots, six stats, types, stages,
  item/ability state and explicit lifecycle fields. The kernel preserves IVs;
  the pinned fixed-level Champions stat formula ignores them. Twelve-set reset
  validation is atomic; snapshots are detached and owned by their Python pool.
  The ABI is `general-roster-state-v1` in intent, version 1 numerically. It has
  **no battle step or native actor projector**. Queue/chance/history state for
  the future transition engine is not yet implemented.
- `general-doubles-v2` independently encodes one P2 perspective in Python and
  JavaScript. Own stats/allocations and four current PP slots, actual sheet
  natures/genders/moves, dynamic first-seen opposing appearances, complete legal
  joint pairs and ordered preview choices are retained. Unknown opponent item/
  ability is -1; publicly empty/consumed item is 0. Full public journals/history,
  durations, identity corrections and own menu details survive in canonical
  UTF-8 context bytes. Faint status is represented explicitly. This remains a
  reference adapter until the native projector implements the same semantics.
- `CapabilityGate` binds the exact build, corpus, regulation, per-team semantic/
  base/family/source/runtime identities, callback/dependency worklists and
  proposed opponent pool. Missing mechanics and absent expanded evidence reject
  before training reset. A roster-build schema cannot declare itself a battle
  backend, and claimed passing counts cannot admit it. `reset_training` has no
  fallback or transition path. Existing `FastBatchPool` admission stays exact
  and unchanged.

The source cohort is frozen in `config/selfplay/p3b.json`:

1. `0abc5f03067dbc5df1659e2aa10c0fd582f25aa32bf122a463ce22aecb0d2bd6`
2. `6cf07545295d708b6b223386abd662ab24cc3b489f925a1d1c458aae3462a0c8`

These are the review's first two engineering candidates, spanning two bases and
two families. Their original sets were not altered. The native build and full
1,250-team requirements manifest are under `tmp/selfplay-p3b-build-07/`.
The final data/diagnostic run is `tmp/selfplay-p3b-data-04/run-manifest.json`.
Its `coverage-delta.json` records 1,250 teams / 1,210 bases / 969 families total,
and native battle admission of 0 teams / 0 bases / 0 families before and after.
The first two candidates require eight base species, 27 moves, seven items,
ten selected/base-or-Mega abilities and two Mega forms. Literal dependency
extraction remains a worklist; manual semantic closure is a mandatory missing
requirement, not a claim of completeness.

## Validation and measurements

The final targeted suite passed **233 pytest tests**: 150 self-play and 83
adjacent, zero skips. The adjacent suite used the established offline outside-
sandbox route. Three new Rust tests and two unchanged P3a Rust tests passed.

New P2 replay verified all 240 attempted transitions and 16 final states.
Its legal-game run completed 16/16 games, 239 accepted boundaries, 420 actor
decisions and 164 turns. Warm measured throughput was 226.04 actor decisions/s,
88.26 turns/s and 8.61 games/s over 1.858 seconds. This small reference diagnostic
includes full persistent history transport; it is not a controlled before/after
speed benchmark.

The data run checked 7,500 unique original sets across all 1,250 teams against
their sealed P1b stat records, with both mirrored native rosters. Twelve selected
sets additionally have fresh pinned-engine stat and four-slot PP comparisons.
The initialization timing is reported separately in `roster-report.json`; it
includes Python projection, native reset, comparisons and hashing, and must
not be described as native battle throughput.

Sixteen new **reference-only** complete games exercised mirrors/crosses, both
orientations, CTS/OTS, roster permutations and ordered bring-four choices:
236 boundaries, 164 turns and 504 independently matched generalized actor views.
Their public logs include both Mega forms, Parting Shot, Competitive, Intimidate,
Focus Sash consumption and status effects. These are reference observations,
not native mechanic witnesses or a strength result. The schedule, exact choices,
actor hashes, final trusted snapshots and independent adapter output are frozen.

The unchanged P3a kernel still passes 64 differential permutation games /
1,906 boundaries with the new oracle, zero mismatches/exits/prefixes. The
original 100k-boundary campaign remains tied to its old frozen oracle. Historical
P3a speedups remain applicable only to its synthetic slice. Real-team native
complete-game throughput, learned-policy throughput and strength are unmeasured.

Final preservation/release: `tmp/selfplay-p3b-release-01/run-manifest.json`.
It verifies unchanged prior release artifacts, the clean and adjacent engine
inventories, the starting workspace hash inventory, explicit oracle/document
migration, current runtime, tests, data and manifests. Old bound source/documents
remain frozen. Existing helper/live changes and the helper clean-build pause are
preserved. No corpus assignments, donors or source sets changed.

## Recorded commands and continuation

Run from the repository root with the PokemonChampBot interpreter:

```powershell
$selfplayPython = 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe'
$env:SELFPLAY_FAST_BUILD = 'tmp/selfplay-p3-build-12/build-manifest.json'
$env:SELFPLAY_GENERAL_BUILD = 'tmp/selfplay-p3b-build-07/build-manifest.json'
& $selfplayPython -u scripts/check_selfplay_reference.py --replay tmp/selfplay-p2-reference-08
& $selfplayPython -u scripts/build_selfplay_general.py --out tmp/selfplay-p3b-build-07
& $selfplayPython -u scripts/check_selfplay_admission.py --build tmp/selfplay-p3b-build-07/build-manifest.json --out tmp/selfplay-p3b-data-04
& $selfplayPython -u -m pytest tests/selfplay -q -p no:cacheprovider --basetemp tmp/selfplay-p3b-start-01/pytest-selfplay-04 --junitxml tmp/selfplay-p3b-start-01/selfplay-tests-04.xml
& $selfplayPython -u scripts/audit_selfplay_admission.py --out tmp/selfplay-p3b-release-01
```

These are recorded invocations. Existing output directories are immutable;
use fresh directory suffixes for rebuilds/checks and point the test environment
variable at that build. The release freezes the adjacent invocation and compiler
commands too. Partial/failed build and diagnostic directories remain diagnostic
history, not admitted evidence.

Review this milestone with the user, then continue the already authorized P3
mechanics work in order. First implement priority/ties, four-slot targets,
spread/redirection and general damage/stat/chance rules in the independent
native engine and canonical future-state adapter. Then implement lifecycle,
terrain/items/abilities, both Mega forms/order, pivots/queued continuations and
PP/Struggle. Add curated combined witnesses and minimize discrepancies.
Do not widen admission until the unchanged cohort passes 100k checked native
boundaries / 1k full differential games, mechanic-specific stochastic/interaction
checks and matched complete-game benchmarks. Keep the family/base/variant sampler
and event caps, and expand beyond two families before scaling training.

P4, training, paid compute, public ladder, live deployment and emulator input
remain unauthorized. Broad P3 and playing-strength replication remain open.
