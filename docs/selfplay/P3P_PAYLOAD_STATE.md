# P3p supported set, move-slot and effect payload milestone

**2026-10-13. Bounded package complete; P3 incomplete.**
**Admitted teams, families, games and boundaries: 0. Playing strength: unmeasured.**

## Executable implementation and conditional contract

The immutable P3o build now has an independent read-only `native-payload-v1`
extension (kind 8). It compares complete original source sets, supported move-slot
values and canonical effect payloads at constructor preview, entry, every later
boundary and restored native continuations. All six source sets on both sides
stay compared after bring-four; extant Pokemon.set must alias its original
Side.team entry. Side.team itself remains six members when Battle.runAction(team)
replaces only Side.pokemon. Full actual set JSON is compared, with exact key/type
guards rejecting unknown/missing/undefined properties and malformed allocations.
Constructor-resolved gender does not invent a supplied set.gender field.

Move-slot arrays contain exactly four distinct owned objects with all eight known
keys; each entry must alias its own base slot. Names/IDs/PP/maxPP/targets compare
independently, including exhausted source slots when requests offer synthetic
Struggle. used/disabled/disabledSource stay under the sealed P3l conditional
arguments and typed guards; this export deliberately omits those three caches
and does not assert they are false. Existing active Fake Out guards remain.

Effect payloads retain IDs, source/target roster UIDs, sourceSlot, effectOrder,
freeze timing, durations/counters and supported volatile/terrain state. Global
effectOrder compares independently. Preview constructs all twelve initial
states, then actual native callback lifecycle data supplies retained states.
Exact key/type checks and ownership checks reject aliased mutable effects,
foreign/pruned references, unknown fields/volatiles and sparse/extra array keys.
Format/weather/side/slot/pseudoWeather payloads must have the exact supported
constant/empty shapes. Complete native retained layout remains **17 types /
131 fields**; no gameplay, actor, knowledge reducer or random mechanism changed.
The format constant is generated from `config.regulation.REGULATION`, preserving
the single switch; no new format literal is embedded in source.

Five concrete source arguments in `config/selfplay/payload_contract.json` resolve
**24 further conditional decisions**: two complete source-set containers, six
move-container/slot values, eight effect/terrain/order values, six guarded
format/field/side payloads and two unread faint-history pointers. The stacked
overlay preserves all prior decisions and leaves **14 keys unresolved**. The
813 frozen lexical locations locate reviewed paths and detect drift; they are
not a semantic read proof. Source arguments, exact closure/dependency guards,
independent values and continuation witnesses supply this limited evidence.

Two effect normalizations are explicit and conditional:

- Terrain.target may be absent or the exact current Field, and is omitted after
  guarding. The fieldEvent state-location check resolves the same terrain state
  in either form. A Pokemon/foreign holder rejects.
- Stored volatile sourceEffect is represented by Move ID, with its definition
  and callback source bound. No supported future callback reads its transient
  Move metadata; core partially-trapped, linked-copy/Baton Pass and delayed-hit
  consumers are excluded. Protect reads the incoming attacking Move argument,
  stall reads its counter and flinch reads its target/source context. Generic
  residual End calls provide no stored sourceEffect argument for these effects.
  This does not close active/queued full Move objects or establish arbitrary
  whole-object equivalence. Those remain in the queue/actions contract.

The selected closure rejects new direct/optional stored-source-effect readers
and faint-history readers; exact pinned source binding and the recorded reader
inventory preserve the reviewed transitive context. sourceEffect callbacks of
unknown identity and unmapped IDs reject. faintedThisTurn/LastTurn are core write/
copy histories with no selected read (Retaliate is excluded); totalFainted and
actual faint/replacement/reward state remain independently retained.

## Validation

**837 Python tests passed:** 754 self-play (85 new) and 83 adjacent, no failures
or skips. Adjacent tests used the established authorized offline outside-sandbox
route. **74 final-audit Rust test executions / 66 distinct tests passed:** 62 in
this combined build, ten unchanged dispatcher and two unchanged P3a tests, with
eight overlapping tests. P2 replay verified 240 transitions / 16 final states.

- **original:** 64 complete diagnostic games / 911 boundaries; payload checks at 256 previews, 256 entries and 911 later boundaries. Numeric sequence `451572edb2dafadec3f21e13b05544506640ceb037885886f248beaa28e0899f`. Manifest `tmp/selfplay-p3p-original-final-02/run-manifest.json`.
- **curated:** 50 complete diagnostic games / 688 boundaries; payload checks at 30 previews, 30 entries and 401 later boundaries. Numeric sequence `1e33637fa20451524c99a1144787f4428dadeda832d86a01747dcc28e5513bef`. Manifest `tmp/selfplay-p3p-curated-final-02/run-manifest.json`.
- **priorfresh:** 256 complete diagnostic games / 3510 boundaries; payload checks at 256 previews, 256 entries and 3510 later boundaries. Numeric sequence `9ec3996c9b5c97e0feab04d30db641b2e87ff24b08e9061fdd6a4cb89cf635d7`. Manifest `tmp/selfplay-p3p-priorfresh-final-02/run-manifest.json`.
- **fresh:** 256 complete diagnostic games / 3610 boundaries; payload checks at 256 previews, 256 entries and 3610 later boundaries. Numeric sequence `f9bffce26e3861e2bc7435f67329224d25abec0f5dd210832d60b4819f93bffe`. Manifest `tmp/selfplay-p3p-fresh-final-02/run-manifest.json`.

Main total: **626 complete diagnostic games /
8719 boundaries**, zero mismatches or unexplained exits.
Original/curated/prior-fresh numeric sequences match their sealed P3o counterparts.
Original also includes 192 entry-only cases. Curated includes 20 patched games /
287 narrow-scope boundaries and 30 unpatched games / 401 full-scope boundaries.
Patched full payload/constructor/control/transport/retention/callback exports each
reject 594 times, full actors/DTOs reject 2,296 times and journals 1,188 times.
Those expected exclusions do not admit arbitrary patched mechanics.

Unpatched payload checks: 798 previews,
798 entries, 8432 later boundaries,
plus restored native payloads at every later boundary. Preview Pokemon payloads:
9576; retained Pokemon payloads:
73840; original team-set payload checks:
120336. These count checked states, not independent samples.
Inherited primitive/raw-request/actor/journal/callback/retention/future/reward and
raw native snapshot checks remain intact. Independent later actor perspectives:
16864 plus restored perspectives. Unique post-entry words:
99511; prefix word comparisons: 134034.
These are not constructor-consumption or distribution certificates.

Fresh schedule: 256 games, sealed before edits/outcomes, project RNG 2026102201,
four original-team pairings, CTS/OTS, random permutations and bring-four, four
uint16 constructor words plus uint32 gameplay coupling seed, cap 200. SHA-256:
`0ddb595dcc6ce82ba5ad0385a90a2dcfb109f092352ec6baba8f3e54fe873fb6`.

## Continuation witnesses

The first eight prospective games, one unchanged sealed original living-pivot
game and seven unchanged journal-repair prefixes form the basis. Baseline plus four
profiles execute **45 complete diagnostic games + 35 legal prefixes /
1100 boundaries**:

- `terrain_holder`: 236 changed assignments / 220 boundaries, full reference semantics and native sequences equal.
- `source_metadata`: 66 changed assignments / 220 boundaries, full reference semantics and native sequences equal.
- `faint_history`: 753 changed assignments / 220 boundaries, full reference semantics and native sequences equal.
- `combined`: 1055 changed assignments / 220 boundaries, full reference semantics and native sequences equal.

Total changed assignments: 2110. Terrain
holders toggle absent/exact Field, stored source Move objects are independently
recreated with changed unused metadata, and faint history pointers toggle
null/real same-side Pokemon. No public annotations or retained effect values are
masked. Only witness metadata and earlier documented stack/wall-clock differences
leave the semantic comparison. Actual payload/primitive/raw-request/actor/journal/
reward/chance data remain compared. These focused witnesses are not exhaustive
reachability proofs. All earlier witnesses/artifacts remain sealed and verified,
not claimed as freshly rerun here.

## Diagnostic throughput, exact manifests and preservation

After all validation jobs finished, one warm-up and three sequential timed
repetitions of original 64 games / 911 boundaries measured a median
**2.947987 diagnostic games/s** and
**41.962756 boundaries/s**. Timed seconds:
21.85191929999928, 21.709727599998587, 20.710251900000003.
All timed sequence hashes agree: `67c33c7edd8fd7eeaa151a77940dafaebc817ed75cac760d739530db8ca94c65`.
Included: native payload/primitive/raw-request projections, full native actors
and DTOs, controls, complete journal prefixes, retention/callback/future/ordered-
chance/trusted checks, JSON/NumPy transfer, equality, rewards and hashing.
Excluded: reference generation/guards, source certification, build/load/I/O,
raw Debug state, snapshots, independent Python encoder and policy inference.
This is not matched simulator speedup, training throughput or playing strength.

`tmp/selfplay-p3p-build-final-02/build-manifest.json`: envelope `47a4ddc1a3a95e00a9baea76da90a10ef05a8888b07ef2c81f78c82a5191cf1a`; file SHA-256 `11128b1e842c0de90d01824de375240ea0810859ddf4de9a847214000b2049ea`.
`tmp/selfplay-p3p-witnesses-final-02/run-manifest.json`: envelope `88bae2bccfb6a85567ee4a0262b4670eef53fc30e047fbab15ff9dfff858f2c6`; file SHA-256 `2c4363c316461e1c69dcd89f078715f03a6315e0aaed6c44ebf50055b627e0f4`.
`tmp/selfplay-p3p-benchmark-01/run-manifest.json`: envelope `69b0e6b281d87f8ae19e5f130bae0e44de8621dd10186c18c5bde1dad5b4e569`; file SHA-256 `6adcce13a196d9aea1ec43b62391ee5f129c61fab50573b400394c9891bc5dfb`.

Release: `tmp/selfplay-p3p-release-01/run-manifest.json`, sealed by
`scripts/audit_selfplay_payload.py`. It binds this report and avoids a
self-referential report hash. Audit verifies 2,944 unaffected starting sources,
22 prior releases, 24 prior campaign artifact sets, both full engine inventories
(1,322 and 1,741 files) and all 18 P2 runtime files. Thirteen new root files are
added; the only preexisting edits prepend handoff/continuation records and
preserve their complete previous bytes as suffixes.

Exact arrays/environments/execution grouping:
`tmp/selfplay-p3p-start-01/validation-invocations.json`. `run-validation.py` records
command results and `campaigns.py` groups independent diagnostic processes.
Build/domain/oracle/compiler/linker/Rust commands are bound in manifests;
config-authoring, diagnostic-fork edits, witness and audit authoring scripts
record the implementation recipe. Development evidence is preserved separately
and excluded from final counts: eight games / 89 boundaries, early witnesses and
76 initially passing tests plus one vacuous null-to-null faint-history fixture.
The fixture now makes a real pointer change, and positive terrain-holder coverage
uses a separate name from the invalid-holder test. Final source review then
reproduced JSON-hidden undefined weather/pseudoWeather keys and aliased empty
pseudoWeather maps. Explicit plain/key guards and ownership checks now reject
them; seven new regressions also cover missing keys, prototype drift and shared
slot maps. The first build/campaigns/witnesses and 747-test pass are preserved
under first-pass-evidence.json, separately from final reruns. No retained native
source or gameplay changed during this hardening.

Use PokemonChampBot Python from the repository root and fresh output paths:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/build_selfplay_payload.py --out tmp/selfplay-p3p-build-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_payload.py --build tmp/selfplay-p3p-build-final-02/build-manifest.json --schedule tmp/selfplay-p3p-start-01/fresh-schedule.json --out tmp/selfplay-p3p-check-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_payload_witnesses.py --out tmp/selfplay-p3p-witnesses-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/benchmark_selfplay_payload.py --run tmp/selfplay-p3p-original-final-02/run-manifest.json --out tmp/selfplay-p3p-benchmark-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/audit_selfplay_payload.py --out tmp/selfplay-p3p-release-rerun-01
```

## Continuation and review stop

Remaining keys (all in battle): **log, format, dex, ruleTable, field, sides, prng, prngSeed, queue, actions, sentLogPos, fieldEvent, speedSort, runAction**.
Next close forward engine/Dex/format/rule/queue/action objects and instrumented
dispatcher wrappers with concrete reader/identity/value arguments. Preserve every
source-set/move/effect alias and shape guard and all previous comparisons/witnesses.
Complete raw log mapping and a real sentLogPos backlog bound; observed maximum
here is 525, not a bound.
Then finish constructor/entry and remaining omitted-preview chance consumption,
semantic chance roles/bounds and predeclared distribution/combined-interaction
checks for order, accuracy, critical hits, damage, secondary effects, status and
Protect. Freeze the complete supported contract before unchanged admission gates:
at least 1,000 full games / 100,000 boundaries, no mismatches/unexplained exits,
mechanic/stochastic coverage and exact team/opponent-pool/build/reference
certificate. Only then expand admitted diversity and start P4. Keep legal moves,
items, Mega, switching, replacements and Struggle enabled in the diagnostic domain.

These representations, source arguments and schedules are project defaults,
separate from author disclosures in `docs/SELF_PLAY_REPLICATION.md`. Search and
the partial simulator do not establish performance replication. No paid budget,
training, public ladder play, deployment or emulator input is authorized or
started. Keep the regulation single switch, helper clean-build pause and
unrelated work intact. **Requested milestone review stop.**
