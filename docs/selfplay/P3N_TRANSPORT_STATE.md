# P3n raw-request and transport-state milestone

**Date:** 2026-10-13. **Status:** bounded diagnostic package complete; P3 incomplete.
**Training teams/families admitted: 0. Admission games/boundaries: 0. Strength: unmeasured.**

## Implemented contract

The immutable P3m engine now has a separate read-only trusted `native-transport-v1`
extension. It exports independently constructed **complete raw activeRequest JSON**
for both sides at constructor preview (all six), entry, every later decision and
terminal, and restored native continuations. Reference requests are copied whole,
with no whitelist, normalization or DTO reconstruction. Unknown/extra fields,
absent versus false flags, order, PP, maxpp, targets, disabled flags, Mega flags,
forceSwitch, wait, noCancel and side Pokemon details all participate in equality.
The export also compares side id/name/index and each extant Pokemon's
name/fullname/details/level/gender/pokeball. Omitted Pokemon are explicit nulls
after preview pruning; all twelve identities are checked before pruning.

`config/selfplay/transport_contract.json` supplies six concrete source arguments,
with 878 lexical source locations frozen for drift detection, **not a read proof**.
The 25 new reference decisions are: one complete raw-request value; nine
independently compared identities; eight guarded constructor constants; five
conditional no-op output values; one overwrite-before-annotation cursor; and
one already-started deserialization lifecycle argument. The stacked build overlay
preserves all earlier classifications and leaves **111 keys unresolved**.
Do not use the old unoverlaid retention ledger as the current decision count.

Debug, forced random chance, strict choices, rated/HP-report overrides, battle ID
and stored once-only hints are guarded at the exact facade defaults. The simulator
default no-op send function is bound by its exact source. inputLog/messageLog and
sentRequests/sentEnd only affect discarded output in this facade; input audit-log
equivalence and external BattleStream/server clients are excluded. deserialized
may legitimately change on restore, so it is not forced to a false constant;
start/restart calls after constructor preview remain excluded.

Battle.addMove writes lastMoveLine before an announced move reaches annotations.
Core useMoveInner/getMoveTargets/setStatus/hit steps and the exact selected
Champions callbacks provide the source argument. A step-local executable audit
rejects every attrLastMove or retargetLastMove call before addMove in the same
atomic step. Perturbing retained cursors to -1/0 must preserve actual log suffixes
and both complete public journals. No journal annotations are masked. Audit
wrappers are non-enumerable so the inherited reference-key drift guard and
serialization see the original state keys. No retained Rust declaration changed:
**17 types / 131 fields**, and no transition, actor, journal, or random mechanism
changed. Patched full raw exports reject just like existing full diagnostic APIs.

**Logging is not fully closed.** sentLogPos controls the singleEvent 1,000-line
exception guard. It remains unresolved, as does raw Battle.log's mapping to
persistent journals. The largest observed singleEvent backlog is
**526**; this is a measured
maximum, not a supported-domain bound. Retarget reads observed in the main
campaigns: 0; their pre-overwrite rejection
is instrumented even when not exercised. Complete constructor/static state,
omitted-preview state and chance proofs remain unfinished.

## Validation and scope

**665 Python tests passed:** 582 self-play (41 new) and 83 adjacent tests. No
failures or skips. The adjacent suite used the established authorized offline
outside-sandbox route. **68 Rust test executions / 60 distinct tests passed:**
56 in this combined build, 10 unchanged dispatcher and two unchanged P3a tests;
eight tests overlap. P2 replay verified 240 transitions / 16 final states.

- **original:** 64 complete diagnostic games / 911 boundaries; raw checks at 256 previews, 256 entries and 911 later boundaries. Native sequence `451572edb2dafadec3f21e13b05544506640ceb037885886f248beaa28e0899f`. Manifest `tmp\selfplay-p3n-original-final-01\run-manifest.json`.
- **curated:** 50 complete diagnostic games / 688 boundaries; raw checks at 30 previews, 30 entries and 401 later boundaries. Native sequence `1e33637fa20451524c99a1144787f4428dadeda832d86a01747dcc28e5513bef`. Manifest `tmp\selfplay-p3n-curated-final-01\run-manifest.json`.
- **priorfresh:** 256 complete diagnostic games / 3382 boundaries; raw checks at 256 previews, 256 entries and 3382 later boundaries. Native sequence `deeae07fc4e9f3329ea62a139957f0ab3902fc45483f50cb3699559fd796e4b6`. Manifest `tmp\selfplay-p3n-priorfresh-final-01\run-manifest.json`.
- **fresh:** 256 complete diagnostic games / 3549 boundaries; raw checks at 256 previews, 256 entries and 3549 later boundaries. Native sequence `48479252a3fdb6f2e5636219e874a59e53364fc6e18e9e534ebc73af075affbe`. Manifest `tmp\selfplay-p3n-fresh-final-01\run-manifest.json`.

Together: **626 complete diagnostic games /
8530 boundaries**, zero errors or unexpected exits.
Original, curated and prior-fresh numeric sequences match their sealed P3m
counterparts. Original has 192 additional entry-only cases. Curated contains
20 patched games / 287 narrow-scope boundaries and 30 unpatched games / 401
full-scope boundaries. Patched full transport/control/retention/callback exports
each reject 594 times; patched full actor/DTO exports reject 2,296 times and
public journals reject 1,188 times. These are expected diagnostic exclusions,
not admitted mechanics. Unpatched raw requests/identities are checked at
798 previews, 798 entries and
8243 later boundaries, with restored exports compared
at every later boundary. The inherited full actor/DTO/journal/retention/callback/
future-state/snapshot/reward and ordered post-entry chance checks remain intact.
Independent later actor perspectives: 16486 plus restored
perspectives. Unique post-entry words: 97883; prefix
word comparisons: 133009. These counts are not a chance
distribution or constructor-consumption certificate.

The fresh 256-game schedule was sealed before edits/outcomes: project RNG
2026102001, all four source-team pairings, CTS/OTS, random permutations and
bring-four, four uint16 constructor words plus a uint32 gameplay coupling seed,
200-boundary cap. Schedule SHA-256
`e29d0ced92f4f39126482bb3627f66219328d2c57e1f94e5f260b7f7ab5b9ba9`.

## Continuation witnesses

The basis contains the first eight prospective complete games, one unchanged
sealed original living-pivot game, and seven unchanged legal journal-repair
prefixes. Baseline and four typed perturbation profiles execute **45 complete
diagnostic games + 35 legal prefixes / 1070 boundaries**.
Only witness metadata and the previously documented wall-clock/stack differences
are excluded from semantic reference equality; actual transport state, audit
counts, log suffixes, public journals, actors, rewards and chance remain included.

- `output_history`: 920 actual changed assignments over 214 boundaries; full reference semantics and native sequences equal.
- `move_cursor`: 214 actual changed assignments over 214 boundaries; full reference semantics and native sequences equal.
- `startup_flag`: 230 actual changed assignments over 214 boundaries; full reference semantics and native sequences equal.
- `combined`: 1364 actual changed assignments over 214 boundaries; full reference semantics and native sequences equal.

Total changed assignments: 2728. Witnesses
support the source arguments in a focused domain; they are not exhaustive
reachability proofs or admission games. Existing P3m control witnesses and prior
evidence remain sealed and are artifact-verified, not claimed as freshly rerun.

## Throughput and provenance

After all tests/campaigns finished, one warm-up and three sequential timed
repetitions of the original 64 games / 911 boundaries produced a median
**3.258974 diagnostic games/s** and
**46.389460 boundaries/s**. Timed seconds:
19.63808169999902, 19.88479879999977, 19.18107869999949.
All timed sequence hashes agree: `18b6619b526737ff034ccf92f64a1a3a164214a4205c77207dbc6aebc53948d2`.

This includes independent native raw-request/static-identity projection at
preview/entry/later boundaries, native control, full actors and DTOs, complete
public journal prefixes, retention/callback/future/chance/trusted checks,
JSON/NumPy transfer, rewards, equality and hashing. It excludes source argument
certification, reference generation/guards/audit, build/load/file I/O, raw Debug
state, snapshots, independent Python encoder and policy inference. This is not
matched complete-actor speedup, training throughput, or playing strength.

`tmp/selfplay-p3n-build-final-01/build-manifest.json`: envelope `51c74cab5e0730be5df5ecdddaf368ac35fd37a7c514df307c3b5f4fc87ff840`; file SHA-256 `f6273b5f976fbab6904682195095a3119e17cb0dc8c8d09e96e52cf4c5da20f6`.
`tmp/selfplay-p3n-witnesses-final-01/run-manifest.json`: envelope `324fa3a83102a9752bf309a9aa142f70ef801ffdef5e7fbd8cd12f6f2ec2b4c2`; file SHA-256 `8e28107987300b668425a6ae854bc734b53c8ee4f2492772b4e28d32041ad79c`.
`tmp/selfplay-p3n-benchmark-01/run-manifest.json`: envelope `52b4e3e61b92c1131a78372a3d6139c5c819a30cec767c85e1c29cfd01d56667`; file SHA-256 `a51fd949db274f0db1ccc148dc23a4fcbfcfc3502a423dad7e3b962a2460e16d`.

Release: `tmp/selfplay-p3n-release-01/run-manifest.json`, sealed by
`scripts/audit_selfplay_transport.py`, binds this report, all root additions,
unchanged foundations, tests, schedules and exact invocations. No self-referential
report hash is embedded here. The preservation audit checks 2,918 unaffected
starting files, 20 prior releases, 16 prior campaign artifact sets, the 1,322-file
pinned engine and 1,741-file installed engine, and all 18 P2 runtime files.
The only preexisting edits prepend these continuation records, preserving their
complete previous bytes as suffixes. Thirteen new root files are added.

Development checks caught and fixed preview journal validity handling,
enumerable audit methods and missing Mega display labels in the **new export**
before the final build. Development failures and the passing small eight-game
campaign are preserved under separate tmp paths and excluded from final totals.

Exact argument arrays/environments/execution grouping are in
`tmp/selfplay-p3n-start-01/validation-invocations.json`; `run-validation.py`
records results and `campaigns.py` groups independent diagnostics. Compiler,
linker, Rust tests, reference and domain commands are recorded in manifests.
`config-authoring.py` and `author-forks.py` preserve the concrete source argument
recipe and exact oracle/checker/benchmark substitutions over immutable P3m.

Use PokemonChampBot Python from the repository root and fresh output directories:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/build_selfplay_transport.py --out tmp/selfplay-p3n-build-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_transport.py --build tmp/selfplay-p3n-build-final-01/build-manifest.json --schedule tmp/selfplay-p3n-start-01/fresh-schedule.json --out tmp/selfplay-p3n-check-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_transport_witnesses.py --out tmp/selfplay-p3n-witnesses-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/benchmark_selfplay_transport.py --run tmp/selfplay-p3n-original-final-01/run-manifest.json --out tmp/selfplay-p3n-benchmark-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/audit_selfplay_transport.py --out tmp/selfplay-p3n-release-rerun-01
```

## Next package and review stop

Close remaining constructor/static/reference identities and omitted-preview
state with source-reader arguments and independent retained values. Complete
raw log/journal mapping and a real sentLogPos/backlog bound; preserve the raw
request comparison, guarded no-op facade, cursor audit and all earlier witnesses.
Then finish constructor/entry chance consumption, semantic role/bound traces,
and predeclared distribution/combined-interaction checks for order, accuracy,
critical hits, damage, secondary effects, status and Protect. Freeze the complete
supported contract before unchanged admission thresholds: at least 1,000
complete games and 100,000 boundaries, zero mismatches or unexplained exits,
mechanic/stochastic coverage and exact team/opponent-pool/build/reference
certificate. Only then expand admitted diversity and start P4. All admission
counts remain zero; legal actions, moves, items, Mega, switching and Struggle
stay enabled in the supported diagnostic cohort.

These source arguments/state choices/schedules are project defaults, separate
from disclosed author details in `docs/SELF_PLAY_REPLICATION.md`. Existing search
and the partial fast simulator do not establish performance replication. No paid
budget, training, public ladder, live deployment or emulator input is authorized
or started. Preserve the regulation single switch and helper clean-build pause.
**Requested milestone review stop.**
