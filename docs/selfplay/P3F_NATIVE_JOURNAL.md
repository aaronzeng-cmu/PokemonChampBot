# P3f native public event journal — 2026-10-12

The native diagnostic extension now owns an ordered, perspective-relative public
event journal through complete games with the two unchanged selected teams.
This milestone supplies public events and preserves the sealed P3e entry actors
and complete-game side components. Persistent public knowledge and full battle
actors after entry remain unfinished. **P3 remains incomplete; zero native
training teams, admission games or admission boundaries are certified.** Playing
strength is unmeasured. The existing search foundation and this diagnostic
extension are not a performance replication of mikumiku37.

## Implementation and disclosure boundary

`tools/selfplay_general/journal.rs` owns typed callback events, deferred faint
messages, captured identities/positions, and health snapshots. The builder
forks the sealed P3e compilation sources into a fresh directory and applies
bounded, recorded source transformations. It never edits the earlier kernels.
The initial public prefix is the sealed P3e preview/entry journal. Subsequent
events originate in native move and lifecycle callbacks, without a reference
simulator, reference observation adapter or Python journal reconstruction at
runtime. Static display labels are extracted from the pinned format dex at
build time; that command and its output are frozen.

The events include switches and Parting Shot annotations, Mega details, move
targets and spread/miss/no-target annotations, Protect, critical hits and
effectiveness, status/thaw/cannot-move messages, boosts and Competitive,
consumed items, heals, recoil, delayed faints, terrain, upkeep, turns and wins.
Effectiveness precedes critical-hit messages. Faint messages follow post-hit
callbacks and precede regular recoil, with remaining faints flushed before
terminal messages. Event-time HP is exact for the owning side and follows the
pinned Champions percentage/color rounding for the opponent. Opponent aliases
are assigned only on public appearance; later references retain the captured
active position or slotless fainted identity. The no-target fallback after both
foes faint names the pinned simulator's first foe object.

Residual handler collection now follows status/volatile/item/field collection
before the existing selection sort and named diagnostic tie draws. The earlier
numeric comparison could not detect reversed heals or burns when their final
states commuted. Whole-journal comparison exposed these differences.

`NativeJournalPool.public_journal(index, side)` returns detached public JSON.
Snapshots own journal events, aliases, cursor and validity. Rejected/stale steps
leave the journal unchanged. Trusted state patches invalidate journal exports;
the implementation does not invent an observation history for patched truth.
Preview-only journal requests and later full actor/view exports fail closed.
Own/menu/request/terminal components remain available at supported boundaries.
The underlying native set whitelist and `reset_training` rejection remain.

All construction, policy sampling and partitioned battle chance coupling used
here are **project diagnostic defaults**, not disclosed author settings. The
original source sets, Mega items and existing spread assumptions are unchanged.
`config/regulation.py` remains the single regulation switch. No P4, learning,
paid compute, public ladder, deployment or emulator input was run.

## Evidence and exact manifests

Authoritative optimized build: `tmp/selfplay-p3f-build-final-02/build-manifest.json`.
Prospective check: `tmp/selfplay-p3f-check-final-02/run-manifest.json`.
Curated check: `tmp/selfplay-p3f-curated-final-02/run-manifest.json`.
Benchmark: `tmp/selfplay-p3f-benchmark-01/run-manifest.json`.
Release: `tmp/selfplay-p3f-release-01/run-manifest.json`.

The prospective campaign covers 256 entry cases and 64 complete games / 911
boundaries, with both pair orders, both mirrors, roster permutations and
CTS/OTS. All 2,334 primary journal perspectives match the independent pinned
reference, as do their snapshot clones. The curated schedule contributes 30
unpatched complete games / 401 public boundaries and 862 journal perspectives.
Its other 20 games use trusted patches and correctly reject public journals
1,188 times, including clone exports. Their trusted state, own/menu/request/
terminal components and rewards are still compared through completion.

Across both campaigns, all 94 unpatched complete games / 1,312 public boundaries
and 3,196 primary journal perspectives match. All 114 diagnostic games / 1,599
trusted projected boundaries, 3,810 side-component perspectives and 1,599
snapshot replays match, zero errors. There are 572 full entry actor perspectives
compared against P2 DTOs and the independent Python and JS encoders, plus 612
preview actor perspectives. The 36,688 events counted in final journal prefixes
include entry-only cases; repeated prefixes and snapshots are not independent
mechanic coverage. All 6,396 later full actor/view requests reject as intended.

All **351 self-play + 83 adjacent Python tests pass, zero skips**. The new tests
cover whole-game event equality, speed-tie residual ordering, the no-target
regression, stale-step atomicity, snapshot replay, detached results, strict side
validation and patch invalidation. Rust passes 18 tests in the combined build,
10 in the unchanged diagnostic dispatcher and two in P3a: 30 executions and 22
distinct tests, accounting for the eight repeated foundation tests. A fresh P3a
permutation regression passes 64 complete games / 1,906 boundaries, no mismatch,
domain exit or truncated prefix. P2 replay verifies 240 transitions / 16 finals.

Build envelope:
`852cee936cfad77b64f784debc90fceb45f536f57f26471e9dab581457e320ed`;
file SHA-256:
`676bc2e16bafd2232f018f83fb16a10974699dbc8de1bf1060b9a19acc93a929`.
Prospective envelope:
`aac41b7672283283027030274872a1e1016a0620ad99e45296428a789460abf6`;
file SHA-256:
`9d883577477cb1ee726b05ad21038b976ebbcefd83c0032b30584c3e327c77be`.
Curated envelope:
`fd9d384dd063ec239a60253479898d34dbbeea3c304413794307c37fdfe00fbc`;
file SHA-256:
`c8ed1bdcde3ece00a1ed6fdb317e3a9d6e129b0c536050bf763fa8ae13ff4b6a`.
Prospective native sequence:
`451572edb2dafadec3f21e13b05544506640ceb037885886f248beaa28e0899f`.
Curated native sequence:
`1e33637fa20451524c99a1144787f4428dadeda832d86a01747dcc28e5513bef`.

Development outputs are retained, including the superseded
`final-01` build/checks. The latter exposed the curated no-target identity issue
and must not be treated as the release. No earlier manifest was rewritten.

## Measured throughput and strength limits

After one warm-up, three sequential 64-game / 911-boundary benchmark repetitions
took **3.3737246, 3.3916211 and 4.2925838 seconds**. Median complete diagnostic
game verification is **18.8700 games/s / 268.6031 boundaries/s**. All three
repetitions produce sequence SHA-256
`aea108c65eddf9f7a8226f5a41291b426d1ebd4f86afecd6c8bed0c36d49b68f`.

This includes set encoding/constructor RNG, preview selection, both full entry
DTOs/native actors, one native execution per battle boundary, trusted projection,
both side-component exports, both complete public journal prefixes, JSON/NumPy
transfer, reference equality, rewards and hashing. Exporting complete prefixes
repeats earlier events. It excludes build/load/reference generation, file I/O,
snapshots, persistent knowledge/full actors after entry and policy inference.
It is neither raw simulation speed nor matched complete-actor throughput and
does not establish speedup over another milestone or disclosed author results.
Python 3.11.15 ran on Windows build 26200 with 16 logical CPUs, sequential CPU
execution, no GPU/inference or affinity pinning. Playing strength remains
unmeasured; no policy was trained or evaluated against mikumiku37.

## Reproduction and continuation

Use the PokemonChampBot interpreter and fresh output paths:

```powershell
$selfplayPython = 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe'
& $selfplayPython scripts/build_selfplay_journal.py --out tmp/selfplay-p3f-build-repro-01
& $selfplayPython scripts/check_selfplay_journal.py --build tmp/selfplay-p3f-build-repro-01/build-manifest.json --out tmp/selfplay-p3f-check-repro-01 --games 64 --entry-cases 256
& $selfplayPython scripts/check_selfplay_journal.py --build tmp/selfplay-p3f-build-repro-01/build-manifest.json --out tmp/selfplay-p3f-curated-repro-01 --schedule tmp/selfplay-p3c-curated-13/schedule.json
& $selfplayPython scripts/benchmark_selfplay_journal.py --run tmp/selfplay-p3f-check-repro-01/run-manifest.json --out tmp/selfplay-p3f-benchmark-repro-01
```

The release freezes exact invocations, interpreter/environment, source copies,
build commands/results, schedules, reference traces, manifests, test XML,
benchmark metadata, preservation audit and regression evidence. Its audit
rechecks all twelve prior release inventories, both complete simulator file
inventories and all 18 current P2 runtime sources. Only the two handoff documents
are prefixed; all their previous contents remain. Ten milestone files are added.
Of 2,829 starting source files, all 2,827 unrelated files retain identical bytes.
Earlier backends, original source teams, split seals and training-only donors,
admission code, regulation and unrelated helper/live work remain preserved.

Stop for the user's requested milestone review. Next build owned persistent
player knowledge strictly from these public events, including HP/status ranges,
identity evidence, move/item/ability observations, boosts/volatiles, active
rosters and field/side conditions. Compare complete P2 DTOs and independently
encoded Python/JS general-doubles-v2 actors at every CTS/OTS boundary, including
snapshot replay and terminal states. Preserve full-export rejection until each
supported boundary passes. The two original teams remain the implementation
cohort; do not expand diversity before their admission gates pass.

Then complete canonical future-state/pending-queue and semantic chance
contracts, including remaining entry/inert-event consumption and rare mechanic
and distribution coverage. Run the unchanged 100k-boundary/1k-complete-game
admission gates before issuing an exact-team/opponent-pool certificate. Measure
matched complete-actor throughput and playing strength before claiming either.
Keep the helper clean-build pause and the existing authorization limits.
