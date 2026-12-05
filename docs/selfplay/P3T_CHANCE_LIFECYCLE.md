# P3t constructor, entry and semantic chance package

**2026-10-14. Larger milestone ready for review. P3 incomplete; admitted training
teams/families/games/boundaries remain zero. Playing strength is unmeasured.**

This package independently replays every original Gen5 constructor/entry draw for
the two unchanged selected teams, including Pokemon omitted at preview. It adds
post-entry semantic roles and full original half-open ranges/results, PRNG owner
and method guards, exact pinned RNG primitive checks and prospectively declared
primitive statistical diagnostics. It leaves **prng/prngSeed unresolved** and the
complete supported-domain contract false. A coupled deterministic word sequence
does not establish the full stochastic law or admission eligibility.

All representations, bounds, probability designs and schedules below are project
choices, separate from disclosed mikumiku37 details in
`docs/SELF_PLAY_REPLICATION.md`. This package is implementation and validation
progress; neither the existing search foundation nor partial native simulation is
a performance replication. No paid compute, policy training, public ladder,
deployment or emulator input was started.

## Executable change and source argument

`NativeChancePool` extends immutable P3s with trusted exports 13/14. Original native
execution, old ordered-word export, source teams, opponent pool, helper/live code,
P2 observation/runtime and regulation configuration remain preserved. The cohort
SHA-256 remains `45c0536db093b281675da539a5aefdfa4318b332046d005159e6b82124e92d86`.
`config/regulation.py` is the sole regulation switch.

Startup export derives from native snapshot-owned original seed, twelve source
sets/genders, selection and original speeds. It never reads reference transcripts
to populate native state, advances live RNG, or mutates the environment. Native
constructor genders/cursor/count must match the independent replay. Source hooks
call the actual original pinned PRNG.random/Gen5RNG.next methods unchanged and
capture before/after four-word states, raw word, original bounds, mapped result,
phase, role and original UID. The Side.addPokemon hook restores immediately after
construction, before the earlier ownership capture. PRNG/Gen5 prototype hooks
restore after entry, before post-entry chance ownership is captured; per-game
methods restore on completion.

The six startup roles cover original roster gender sampling; eight selected team
actions sorted by position and speed; runSwitch insertion; original active entry
sort; the nested TerrainChange eachEvent sort from initial Grassy Surge; and Update
sort. Within each unchanged six-member team the six speeds are distinct (checked
on both sides); a tie has at most two members across sides. Twelve constructor
words + four team-action ties + two insertion ties + two entry ties + two terrain
ties + two Update ties bound startup by **24 words**. Selected SwitchIn effectOrder
values are distinct. Concrete pinned call paths and exclusions are in
`config/selfplay/chance_contract.json`; unknown readers/roles reject.

Post-entry source PRNG.random calls compare full **from/to/result**, source role,
channel, occurrence and actual coupled word to independently labelled native call
sites. Fourteen roles cover targeting, accuracy, thaw, paralysis, Protect, critical
hits, damage, self drops, secondaries, Static, switch insertion and queue/residual/
dispatcher ties. Absolute insertion/shuffle offsets are retained. Target range
depends on eligible actual targets, Protect retains its full denominator, and
every consumed runtime word must be classified. The old deterministic channel
coupling is deliberately preserved; post-entry Gen5 state does not advance in
that diagnostic mode. No continuous source-Gen5 runtime mode is claimed here.

Both historical native lifecycle initialization passes can leave synthetic coupled
entry bookkeeping in their raw trace. It is **not** original source startup RNG.
The new semantic export has an explicit revision-one empty normal form: the first
ordinary submission clears those records/counters before any word consumption.
Native preview and roster revisions must agree. Raw records stay in the unchanged
ordered-word export and complete owned snapshots, with read-only regressions;
later semantic traces compare in full. The separate startup export compares every
actual source Gen5 entry word. This normal form does not erase native raw evidence.

The retained layout is **17 types / 135 fields**. Three new owned FutureDraw fields
(role/range_from/range_to) initialize, clone/restore and have explicit classification
in a derived chance retention contract; parent metadata is preserved. Existing
C ABI structures and prior export values stay unchanged. Generated native edits
are enumerated in build artifacts. Guarded source PRNG/RNG/seed-array owners,
prototypes, descriptors, aliases and method identities reject replacements,
proxies, getters without invoking them, foreign receivers before consumption and
direct-next draws without semantic ownership. These guards do not close the two
remaining complete PRNG/driver future-state decisions.

## Validation

**1,159 Python tests passed: 1,076 self-play (88 new), 83 adjacent;
no failed/skipped cases in final XML.** The adjacent offline suite passed using the
established authorized outside-sandbox route. **91 final Rust test executions /
83 distinct tests:** 79 combined, ten unchanged dispatcher, two unchanged P3a,
eight overlaps. Six new Rust tests cover read-only replay/cursor validation,
omitted-preview consumption, frozen Grassy Terrain entry, semantic ownership and
corruption, mapping extremes and invalid-seed/no-mutation handling. The release
audit freshly reruns Rust and P2 replay (240 transitions / 16 final states).

- **original:** 64 full diagnostic games / 911 boundaries; 256 previews, 256 entries, 911 later chance comparisons. Numeric sequence `451572edb2dafadec3f21e13b05544506640ceb037885886f248beaa28e0899f`. Manifest `tmp/selfplay-p3t-original-final-03/run-manifest.json`.
- **curated:** 50 full diagnostic games / 688 boundaries; 30 previews, 30 entries, 401 later chance comparisons. Numeric sequence `1e33637fa20451524c99a1144787f4428dadeda832d86a01747dcc28e5513bef`. Manifest `tmp/selfplay-p3t-curated-final-03/run-manifest.json`.
- **priorfresh:** 256 full diagnostic games / 3752 boundaries; 256 previews, 256 entries, 3752 later chance comparisons. Numeric sequence `dc437519ec7e06b953b2e98957e3f7969179bce16ed9bda53eb8c36c5df9231b`. Manifest `tmp/selfplay-p3t-priorfresh-final-03/run-manifest.json`.
- **reviewfresh:** 256 full diagnostic games / 3476 boundaries; 256 previews, 256 entries, 3476 later chance comparisons. Numeric sequence `185bf701d16ca1790c6258c355dac9dc5b75c050bebc7a3f0c0426c11d0c4b4d`. Manifest `tmp/selfplay-p3t-reviewfresh-final-03/run-manifest.json`.
- **fresh-a:** 256 full diagnostic games / 3428 boundaries; 256 previews, 256 entries, 3428 later chance comparisons. Numeric sequence `1fb9edc3bfba14675a94705e91cb8a11ba50198127446cf52e6abd280266a082`. Manifest `tmp/selfplay-p3t-fresh-a-final-03/run-manifest.json`.
- **fresh-b:** 256 full diagnostic games / 3338 boundaries; 256 previews, 256 entries, 3338 later chance comparisons. Numeric sequence `811a40011238fafbad6e4d6ed45a36b2b06f4e5f8dd9432224acc6706896ad64`. Manifest `tmp/selfplay-p3t-fresh-b-final-03/run-manifest.json`.
- **fresh:** 256 full diagnostic games / 3451 boundaries; 256 previews, 256 entries, 3451 later chance comparisons. Numeric sequence `4ca4859ca8a2bbc5eddd2326719b08851496332f5e37ca6b92f7fd6dab97f317`. Manifest `tmp/selfplay-p3t-fresh-final-03/run-manifest.json`.

Main total: **1,394 complete diagnostic games /
19,044 boundaries**, zero final mismatches/unexplained
exits. Every source transcript was freshly regenerated for this package on the
final code; no failed first-pass reference was reused. All six unchanged P3s
campaign numeric sequences and schedules match their sealed counterparts.
Original includes 192 extra entry-only cases. Curated retains 20 patched games /
287 narrow-scope boundaries and 30 unpatched games / 401 full-scope boundaries.
New full chance exports reject 1,188 times on patched cases; previous complete
exports/actors/journals retain their rejection counts and narrower comparisons.

The new 256-game schedule was fixed before edits/outcomes with project RNG
2026102601, independent four-uint16 constructor seeds and uint32 coupled seeds,
all four unchanged pairings, CTS/OTS, source roster permutations, ordered bring-four
and cap 200. Schedule SHA-256:
`f74593187ba5f43ae71c95e3d160b29f2db2f1528731b582da093613110ce8c7`.

Unpatched main comparisons: 1,566 previews,
1,566 entries, 18,757 later boundaries,
plus restore/continuation checks. Constructor words 15,660,
including 5,164 omitted-preview words; entry words
4,173. Observed maximum startup
21 is coverage, not the 24-word
source bound. Aggregate startup role counts: `{"entry-insertion": 912, "entry-order": 912, "entry-terrain": 438, "entry-update": 912, "gender": 15660, "team-tie": 999}`.
Unique classified post-entry role counts: `{"accuracy": 23806, "critical": 26833, "damage": 26833, "dispatcher-tie": 73909, "paralysis": 2485, "protect": 537, "queue-tie": 10029, "residual-tie": 9995, "secondary": 14385, "self-drop": 2441, "static": 631, "switch-insertion": 36, "target": 19842, "thaw": 91}`.
Repeated boundary prefixes are separately counted; roles are not inflated by
rechecking a suspended trace. Every earlier actor, journal, raw request/log,
static-data/queue/payload/control/retained-state comparison and complete owned
snapshot comparison remains enabled in the main checker.

Twelve reject/restore profiles plus their basis execute **117
full diagnostic games + 91 legal prefixes / 2,002
continuation boundaries**. The basis includes eight fresh games, the unchanged
pivot game and seven journal prefixes. Timestamp substitutions are the positive
omission witness; all other profiles require positive rejection counts.

- `domain-owners`: 510 rejected/restored changes, 0 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `domain-values`: 510 rejected/restored changes, 0 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `domain-caches`: 510 rejected/restored changes, 0 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `domain-storage`: 510 rejected/restored changes, 0 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `domain-methods`: 340 rejected/restored changes, 0 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `domain-timestamp`: 0 rejected/restored changes, 1277 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `domain-combined`: 2380 rejected/restored changes, 1277 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `chance-owners`: 340 rejected/restored changes, 0 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `chance-seed`: 680 rejected/restored changes, 0 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `chance-methods`: 340 rejected/restored changes, 0 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `chance-combined`: 1360 rejected/restored changes, 0 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.
- `all-combined`: 3740 rejected/restored changes, 1277 timestamp substitutions, 154 continuation boundaries; complete reference semantics and native sequence equal.

Two unchanged legal all-switch games completed through turn-limit ties with
**2,000 fresh chance boundaries and 2,000 restored chance boundaries**. Startup,
semantic traces, ordered words, restored projected states and rewards compare at
every boundary. Full actors/views/raw logs/all previous exports and complete raw
native snapshot equality compare **at terminal only** in this targeted harness.
The prior P3s full all-export/all-actor/full-snapshot 2,000-boundary horizon is
separately verified and preserved; it is not claimed freshly rerun at every
boundary for this package. Both cases/schedules and terminal prior export hashes
remain unchanged.

## Primitive stochastic design and limits

Design SHA-256 `f77d46a87d101cf0cfc4c8cf75a5369f85ab00f436241c1a7aef9b203f3c7efd`
was frozen before outcomes. Project RNG 2026102602 selected 32,768 independent
uniform four-uint16 seeds. Native and actual pinned original PRNG agreed on
**131,072 Gen5 words and complete states, 10,428 boundary range cases, 360,448
sample mappings, and 98,304 shuffle permutations and resulting states**.
Widths are 1,2,3,4,8,10,16,24,100,256,729; exact bin boundaries and neighbors test
offsets 0,1,5, with fixed word extremes. Shuffle sizes 2/3/4 are checked.

The 1,189 predeclared marginal/permutation/two-leading-bit joint cells passed:
maximum |z| **3.667618586** (limit 6), minimum exact binomial
p **0.000292251435514**, Bonferroni threshold
**8.41042893188e-07** (familywise alpha .001).
These are primitive diagnostics, not mechanic/combined-interaction distributions,
an exhaustive randomness proof, or a replacement for admission coverage. Native
range entry points restrict widths to 2^21 so products fit exact JS integer
precision; production cohort widths are smaller. No probability threshold,
source team or predeclared schedule was changed after failures.

## Preserved development failures

The first development source capture rejected a temporary Side.addPokemon hook;
restoring it immediately after construction fixed the ownership mismatch. One
test launch raced an unfinished build and recorded missing-manifest errors; that
XML is retained and excluded from passed evidence. Dev builds 01-05, dev checks,
primitive checks, final candidates 01/02 and exact commands remain preserved.

The first final pass exposed omitted Grassy Surge TerrainChange sorting in startup
replay, including journal prefixes 2/4 and horizon entry. The source role and
independent native replay now include that sort and the bound is 24; two Python
regressions and one frozen-reference Rust regression cover it. A subsequent code
check identified revision-one synthetic native entry records and added the
explicit read-before-overwrite normal form described above. Final build 03 passed
the 88 targeted tests and 154-boundary replay basis before larger reruns. Failed
first-pass manifests/transcripts and partial witness/horizon files are sealed
separately, never added to final passed totals. No finding implies corruption of
the existing sealed P3s corpus or diagnostic campaigns.

Six first-pass main manifests recorded 403 startup-length mismatches, all at
`.startup.draws.length`; the curated first-pass job was not reached after the
original job failed. Those failures remain visible and are excluded from final
passed evidence. The seven final campaigns all regenerated source references.

The initial release seal is retained at `tmp/selfplay-p3t-release-01/run-manifest.json`.
The final seal is revision 02: report wording now distinguishes Side hook restoration
after construction from RNG hook restoration after entry. Runtime code, campaigns,
tests and measurements are unchanged; final preservation/Rust/replay audits rerun.

## Measured throughput and exact manifests

After all validation jobs finished, one warm-up and three sequential CPU timed
64-game / 911-boundary repetitions measured median
**2.759185 diagnostic games/s** and
**39.275274 boundaries/s**.
Seconds: 23.19525530000101, 24.28938790000393, 22.38944279999123.
Timed sequence: `1a2c1f5ab7ab720ae624d57691e29459731a40d1e5dc9452bca0fb846bd2eff7` (all repeats equal).
Includes independent startup recomputation/semantic exports and all prior native
projections, DTOs/actors/journals/rewards, JSON/NumPy transfer, equality and hashing.
Excludes source generation/guards, certification, build/load/file I/O, complete raw
Debug state, snapshots, Python independent actor encoding and policy inference.
This is diagnostic throughput, not collection speed, matched simulator speedup or
playing strength. Hardware/execution details and inclusions/exclusions are in the
benchmark manifest. **Strength remains unmeasured.**

`tmp/selfplay-p3t-build-final-03/build-manifest.json`: envelope `91ce0845829244966e59657f5a191dd16bfa664c432a3c39b737440a3c76575c`; file SHA-256 `04a280f7f3616382fd129f8d942106945391d32ea4b28a2ef298dcceece054d5`.

`tmp/selfplay-p3t-witnesses-final-03/run-manifest.json`: envelope `3df4cec2615abfc032b243000dc3f86e2d9c1b39aed92274baee5528e36bafd5`; file SHA-256 `36b6d028c73f4afac055e9c763270aa411a7797e0b0374936a441285e035449d`.

`tmp/selfplay-p3t-horizon-final-03/run-manifest.json`: envelope `8883f0f2255a8fd9e38c41fdb9a6bd738b6782be7027e7e84c415dabe905fa90`; file SHA-256 `8cb47a86e196d403c4fdc1a01221403ca4dc54e2087e0f2e1163dc868f578811`.

`tmp/selfplay-p3t-primitives-final-03/run-manifest.json`: envelope `6006295fa38b3f27534deaa7e0a9ab9b2410e553398a1b78dbc3aa1a223cd028`; file SHA-256 `9e0ef4d0316ed5c4aacbd04e14b74f729141a95b963fc4c14c16d59eb223176f`.

`tmp/selfplay-p3t-benchmark-01/run-manifest.json`: envelope `17bee8de5949737b5417df2323b5ded0eede8100a9ba00713f98f72644fcabf0`; file SHA-256 `50f9cf539b1ac70639e932cce710a90de79146078eace006f73be0134f222b79`.

Release: `tmp/selfplay-p3t-release-02/run-manifest.json`; the release audit binds
this report without circular self-reference. It verifies **3,001 unaffected
starting sources**, 26 previous releases, 42 previous main campaign manifests,
independent review evidence and previous first-pass evidence; both full engine
inventories (1,322 pinned / 1,741 installed files), all 18 P2 runtime files, and
the unchanged cohort. Sixteen root files are added; only the two continuation
documents are prepended with their complete old bytes preserved as suffixes.
Unrelated dirty work and the helper clean-build pause remain preserved.

Exact arguments/environments, per-command return codes, source copies and
compiler/linker/native-test records are bound in run manifests and
`tmp/selfplay-p3t-start-01/validation-invocations-02.json`. First-pass commands and
failed artifacts remain separate. For reruns use the PokemonChampBot interpreter
from repository root, the sealed build and schedule, and a fresh tmp output:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/build_selfplay_chance.py --out tmp/selfplay-p3t-build-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_chance.py --build tmp/selfplay-p3t-build-final-03/build-manifest.json --schedule tmp/selfplay-p3t-start-01/fresh-schedule.json --out tmp/selfplay-p3t-check-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_chance_witnesses.py --build tmp/selfplay-p3t-build-final-03/build-manifest.json --out tmp/selfplay-p3t-witnesses-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_chance_primitives.py --build tmp/selfplay-p3t-build-final-03/build-manifest.json --design tmp/selfplay-p3t-start-01/probability-design.json --out tmp/selfplay-p3t-primitives-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/check_selfplay_chance_horizon.py --build tmp/selfplay-p3t-build-final-03/build-manifest.json --schedule tmp/selfplay-p3t-start-01/horizon-schedule.json --out tmp/selfplay-p3t-horizon-rerun-01
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -u scripts/audit_selfplay_chance.py --out tmp/selfplay-p3t-release-rerun-01
```

## Continuation and admission gates

Next implement an explicitly isolated continuous original-Gen5 path from
constructor through terminal, preserving this legacy deterministic coupling.
Independently compare native/source cursor, original call sequence, full bounds,
results, source drivers and snapshot-restored future behavior; close all PRNG/
driver ownership and read-before-overwrite arguments. Predeclare and test actual
mechanic distributions and combined interactions for order, accuracy, critical
hits, damage, secondaries, status and Protect with appropriate uncertainty and
multiple-comparison control. Primitive checks and coupled traces alone cannot
close these gates. Preserve all earlier positive/rejection-restoration witnesses
and independent comparisons; legal original moves/items/Mega/switching/
replacements/Struggle stay enabled.

Only after the complete supported contract freezes, run the unchanged exact-team/
opponent-pool/build/reference admission minimums: **1,000 full games / 100,000
boundaries**, zero mismatches/unexplained exits and required mechanic/stochastic
coverage. Earlier diagnostic games under incomplete contracts cannot be summed
as admission evidence. Then admit those exact teams, expand admitted diversity,
measure collection throughput and proceed to P4. **P3 remains incomplete; zero
admission. Check back after this larger package before the next implementation.**
