# P3e native entry actors and battle boundary components

2026-10-12. The native public prefix now extends from preview through initial
switch-in, Grassy Surge, Intimidate, Competitive and the first move request.
Complete-game own-team state and legal requests are native as well. **P3 and
training admission remain incomplete: zero teams/families are admitted.**

## Executable change

`tools/selfplay_general/boundary.rs` extends the sealed P3d build in a separate
DLL. Earlier runtime sources and builds are unchanged. The builder checks the
foundation, P2 runtime and complete pinned engine inventory, copies the frozen
foundation, and records seven exact, single-occurrence preview-source edits.
The compilation root adds one include. Static names/IDs come from the sealed
Dex and preview metadata; no reference actor or transition is executed by the
native runtime. Python uses the PokemonChampBot environment and the format
continues to come exclusively from `config/regulation.py`.

`NativeBoundaryPool.side_components(index, side)` returns a detached
`native-side-components-v1` DTO with the six original own roster entries,
current stats/HP/status/item/ability/move-slot PP, own move menu, complete P2
request and terminal outcome. It covers ordinary moves, Mega, voluntary
switches, replacement/pivot requests, waiting and terminal states. Requests
retain P2 ordering, semantic actions, all feasible joint pairs, the 147-entry
first mask and conditional second actions. Exhausted PP yields Struggle at
request slot one/code nine while its native execution slot remains four.
Mega is unavailable in the Struggle menu.

The export matches P2's less obvious details: omitted sets retain display
names and initial stats including HP; fainted active objects have no own
active slot; terminal status follows the pinned simulator's actual checkpoint
rather than inferring `fnt` from zero HP. Side-local request construction does
not inspect opponent health, moves, allocations, held items or abilities.

The full DTO/actor methods inherited as `preview_view` and `preview_actor`
now also export the initial entry boundary (revision one). Rust creates both
complete P2 DTOs and independent `general-doubles-v2` arrays with lossless,
canonical public context bytes. The journal retains relative identities,
appearance order, exact own/quantized foe HP, types, boosts, entry ability
evidence and terrain duration uncertainty. Known opposing ability/species
codes are decoded from the cached public journal, not current hidden state.
OTS still includes the pinned published natures and sampled genders.

Native Gen5 reconstruction consumes tied team-selection ordering, equal-speed
runSwitch insertions and all-active ordering before entry callbacks. Callbacks
run in that order for both numeric history and public evidence, including which
mirror Rillaboom sets terrain. This verifies the entry event prefix, **not the
entire remaining reference RNG state**. Later gameplay retains the inherited
project partitioned-chance diagnostic protocol and isolated reference event
sorts. These choices, schedules and uniform policies are project defaults,
not disclosed mikumiku37 settings. No playing-strength/performance replication
is claimed for this implementation or the existing search foundation.

Snapshots own the entry journals as well as the preview metadata, pending
queue, native history and reward-delivery state. Rejected calls leave both
sides unchanged. Full DTO/actor exports reject after any battle step. Trusted
curated patches invalidate the full public prefix immediately; side-local
components remain available. This prevents stale entry knowledge from being
mistaken for a later battle observation. Training reset continues to reject.

## Verification and exact evidence

Final optimized build:
`tmp/selfplay-p3e-build-final-01/build-manifest.json` (28 artifacts), envelope
`829403da48fe671257bc1c573483b763a4e1578f9a3e3dca04f9f71c94313002`, file SHA
`1f694a2036fd5b05cddfc3f335c880d93a4e5eec67c371f4f00fd162193f482f`.

Prospective campaign:
`tmp/selfplay-p3e-check-final-01/run-manifest.json`, envelope
`0f74fcc6c39fb21ff34d8141ffb017ab7c690ccadd2a78e6ca08e766375c1364`, file SHA
`3df5d9ecd61025ff3f6a98bf7849618990e9c6c9fabca04a9fc5ae0518517e38`.
It covers 256 independent ordered entries across both team orientations,
both mirrors, roster permutations and CTS/OTS. All 512 full entry actor
perspectives match fresh P2 DTOs and the independent JS and Python encoders.
All 512 preview perspectives also match. The first 64 cases play complete
unrestricted diagnostic games, matching 911 projected boundaries and 2,334
side-local boundary component exports (including initial entries).

Curated campaign:
`tmp/selfplay-p3e-curated-final-01/run-manifest.json`, envelope
`e580f0ff74850b847ed9d3c0413ce66d9ef305ab4c02c5d9fc37fa6019561b52`, file SHA
`8c10fbce0d168bc9e7d60ae30364e419c2c087f97f22c95d7a012aa4e1d0c36d`.
The unchanged P3c curated schedule supplies 50 complete games/688 boundaries:
PP exhaustion/Struggle, Parting Shot/Competitive including caps, Good as Gold,
Mega Levitate and Mega No Guard. Twenty cases have explicitly trusted initial
patches and supply component evidence only. The other 30 contribute 60 full
entry actor perspectives. All 1,476 component exports match.

Together: **114 complete diagnostic games, 1,599 projected boundaries,
572 full entry actor perspectives and 3,810 side-local component exports**,
zero mismatches/domain exits. Counts exclude duplicate snapshot exports.
Each battle boundary is independently resumed from an owned snapshot and
compared, including native history, components and one-time rewards. All
6,396 attempted later full DTO/actor exports correctly reject. These are
**zero admission games/boundaries**, because complete later public actors
and canonical future-state/chance comparison are still missing.

The final suites pass **330 self-play + 83 adjacent Python tests**, zero skips,
in 79.69 s and 8.25 s respectively. This includes 31 new targeted tests for
full fresh entry actors, seed extremes and mirror ties, complete game requests,
snapshots, atomic rejection, detached outputs, buffer limits, strict sides and
patch/Struggle behavior. Seventeen new-build Rust tests plus ten unchanged
dispatcher and two unchanged P3a tests pass: 29 executions, 21 distinct tests
(eight foundation tests repeat). The fresh unchanged P3a run matches 64 games
and 1,906 boundaries. P2 replay verifies 240 transitions and 16 final states.

Development builds/runs and two early failing targeted runs remain separately
under `tmp/selfplay-p3e-*`; they are not substituted for the final evidence.
Development comparisons exposed the omitted-set and faint/status DTO details
described above. A test-harness constructor seed discrepancy was corrected:
the new oracle now honors all four explicit construction words, including
the extreme-seed cases. Existing P2/P3d code was not changed.

## Measured throughput and strength

`tmp/selfplay-p3e-benchmark-01/run-manifest.json` records one warmup and three
repetitions of the same 64 complete games/911 boundaries. Measured times are
2.6680486, 2.3722873 and 2.1928620 s; median **26.9782 diagnostic games/s** and
**384.0176 boundaries/s**. Every measured sequence matches
`5e712224a11f66568c731bd9c07b318d635138315b51e7e433c613cf797b7ddc`.

The measurement includes original-set encoding and constructor RNG, ordered
preview/entry, both complete entry DTOs and native actors, one native execution
per battle boundary, trusted state transfer/projection, both complete side-local
DTOs, JSON/NumPy transfer, reference comparisons, rewards and sequence hashing.
It excludes compilation/loading, reference generation, file I/O, snapshots,
later full actors/journals and policy inference. It is neither raw simulation
speed nor complete actor-game throughput; it cannot be compared directly to
the P3c two-execution snapshot benchmark or a disclosed author throughput.
Sequential CPU execution used Python 3.11.15, Windows build 26200 and 16 logical
CPUs, without affinity pinning or GPU/inference. Strength remains unmeasured;
no policy was trained or evaluated against mikumiku37 or on a public ladder.

## Reproduction, preservation and continuation

Use `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe`:

```powershell
$selfplayPython = 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe'
& $selfplayPython scripts/build_selfplay_boundary.py --out tmp/selfplay-p3e-build-repro-01
& $selfplayPython scripts/check_selfplay_boundary.py --build tmp/selfplay-p3e-build-repro-01/build-manifest.json --out tmp/selfplay-p3e-check-repro-01 --games 64 --entry-cases 256
& $selfplayPython scripts/check_selfplay_boundary.py --build tmp/selfplay-p3e-build-repro-01/build-manifest.json --out tmp/selfplay-p3e-curated-repro-01 --schedule tmp/selfplay-p3c-curated-13/schedule.json
& $selfplayPython scripts/benchmark_selfplay_boundary.py --run tmp/selfplay-p3e-check-repro-01/run-manifest.json --out tmp/selfplay-p3e-benchmark-repro-01
```

Choose fresh output directories. Exact final invocations, environment variables,
source copies, command results, manifests, benchmark metadata, test XML and
regression evidence are frozen in
`tmp/selfplay-p3e-release-01/run-manifest.json`. Its audit rechecks all eleven
prior release inventories, both complete simulator inventories and the 18
current P2 runtime sources. Of 2,820 starting source files, all 2,818 unrelated
files retain identical bytes; only the two current handoff documents are
prefixed, preserving their older content in full. Nine milestone files are
added. Original selected teams/Mega items, corpus seals/splits/donors, regulation,
admission code, earlier backends and helper/live behavior stay preserved.

Stop for the requested milestone review. Next, promote the entry public event
representation into an owned journal emitted by actual native move/lifecycle
callbacks. Include move targets/annotations, crit/effectiveness, status and item
sources, exact HP at the event, delayed faint ordering, Mega, Update/residual,
pivot/replacement and terminal events. Build persistent knowledge from public
evidence and compare complete P2 DTOs and both independent actors at every
boundary in CTS/OTS. Preserve rejection after unsupported/publicly unverified
boundaries until that is implemented. Complete canonical future-state and
semantic chance coverage, including remaining entry/inert-event consumption,
rare mechanic/distribution gates and pending queues. Only then run the unchanged
100k-boundary/1k-complete-game admission gates and issue an exact-team/opponent-
pool certificate. Measure matched full-actor game throughput before expanding
diversity. No P4, training, paid compute, public ladder, deployment or emulator
input is authorized. Keep the helper clean-build pause.
