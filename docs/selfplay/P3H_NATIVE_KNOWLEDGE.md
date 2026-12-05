# P3h native persistent public knowledge and complete actors

2026-10-12. The separate native fork now maintains player knowledge after entry
and exports complete P2 DTOs and independently encoded `general-doubles-v2`
actors through terminal. This closes the missing later observation/export
work package for the unchanged two-team diagnostic cohort. **P3 and training
admission remain incomplete: zero admitted teams, families, games and boundaries.**

## Implementation and boundaries

`tools/selfplay_general/knowledge.rs` reduces perspective-relative native public
events into persistent knowledge. It records appearances and prior appearance
state, observed moves and identity evidence, known items/abilities, public HP
fractions and intervals, status evidence, sparse boosts, Protect and terrain
duration. Event history remains ordered and immutable. First appearances and
returning switches retain the P2 semantics, including clearing the outgoing
appearance's boosts/volatiles. Mega details and publicly revealed stones are
independent evidence. The reducer takes public JSON and static pinned Dex
metadata; it receives no opponent battle state or random seed.

The Rust actor projector derives foe rows, observed moves and lossless canonical
UTF-8 context from that knowledge, together with allowed own components and
the public OTS sheet. Python only transports the native JSON/NumPy result.
Neither independent Python nor JS actor adapter runs in the native export path.
`NativeKnowledgePool` provides `observation_view` / `actor_view` and preserves
the diagnostic preview/step/snapshot interface. Its training entry point rejects.

Snapshots own both knowledge objects and their cursors. Rejected choices leave
the objects unchanged; pool instances are isolated and returned values detached.
Trusted patches invalidate full knowledge/actors and journals. Own components
remain available for explicitly patched diagnostics. Unsupported public event
semantics invalidate full exports. This reducer is restricted by the existing
native two-team guard: it does not claim native Illusion, Transform or Baton
Pass coverage. Those P2 reference semantics and historical fixes remain intact.

`build_selfplay_knowledge.py` verifies and copies sealed P3g into a fresh build,
records bounded source transforms, adds the reducer/static lookup tables and
keeps all mechanics, journals and random coupling unchanged. Older sources,
backends and build outputs are preserved. `config/regulation.py` remains the
single regulation switch.

The reference oracle is a checked fork of the sealed journal oracle. Its only
semantic additions export complete views and independently projected JS actors
at every boundary. Actor context uses lossless base64 storage; comparison
decodes the original byte array. Complete games stream as JSONL to avoid V8's
single-string size limit and bound reader memory to one game. This is artifact
storage, not observation filtering or a changed chance coupling. The release
audit checks the exact oracle transformation.

## Evidence gates

Five final campaigns have zero errors:

- Original regression: 64 complete games / 911 boundaries and 192 additional
  entry-only cases; 512 entry and 512 preview actor perspectives.
- Unchanged P3CF independent review schedule: 256 complete games / 3,552
  boundaries.
- Former P3g held-out schedule, now a regression: 256 / 3,720.
- Unchanged curated schedule: 50 / 688. Thirty unpatched games / 401 boundaries
  compare complete public actors; twenty patched games / 287 boundaries remain
  outside that domain and reject full public exports.
- Prospective P3h schedule: 256 / 3,470. The gameplay seeds, independently varied
  four-word constructor seeds, permutations, bring orders, all four team
  pairings and CTS/OTS modes were fixed before implementation/outcomes, using
  project RNG seed 2026101401. No native correction was needed on this schedule.
  It is retained as a regression for subsequent work.

Total: **882 complete diagnostic executions / 12,341 projected boundaries**.
Complete DTOs and native/independent JS/independent Python actors pass for
**862 unpatched complete executions / 12,054 boundaries**, comprising 24,108
later perspectives plus 24,108 cloned perspectives, 2,108 entry and 2,148
preview perspectives. Public journals, side components, legal requests,
terminal rewards, snapshot replay and diagnostic channel-10 boundary draw totals
also pass. Patched cases produce 2,296 expected full-export rejections and
1,188 journal rejections. Reused schedules are regression executions, not new
independent evaluation games or admission games.

**470 Python tests pass: 387 self-play + 83 adjacent, zero skips.** The 29 new
tests include 15 complete games, all seven legal journal-repair prefixes,
transaction preservation, detached/read-only actor results, patch invalidation
and pool isolation. Four new Rust tests cover HP privacy/color intervals,
unsupported semantics, actual post-step hidden-opponent perturbations in CTS/OTS,
and invalidation/snapshot cursor ownership. Combined validation is **49 Rust
test executions / 41 distinct tests**: 37 in this build, ten unchanged dispatcher
tests and two unchanged P3a tests, with eight foundation duplicates. P3a remains
64 games / 1,906 boundaries; P2 replay remains 240 transitions / 16 final states.

## Throughput and playing strength

Final sequential CPU benchmark: **3.3602 diagnostic games/s and 47.8298
boundaries/s** (median). Each repetition executes the same 64 games / 911
boundaries; one warmup precedes three timed repetitions of 18.4431943,
19.0466946 and 19.1062174 seconds. All repetition sequence hashes match:
`c953707e1872a2b4e47fee960eec74a30f9a985419e76ec7e23f1c3facab85c8`.

Included: original set encoding, constructor RNG and preview selection/entry,
one native execution per boundary, complete DTOs/native actor exports for both
sides, own/request components, full public journal prefixes, NumPy/JSON
transfer, equality against saved references, terminal rewards and hashing.
Excluded: build/load/reference generation/file I/O, snapshots, independent
Python actor encoding and policy inference. This measures complete export and
verification, not bare simulation or a training collector/learner loop. It is
not comparable to P3g's journal-only rate or the author's simulator rate.

Run: `tmp/selfplay-p3h-benchmark-02/run-manifest.json`, after campaign/test jobs
finished. Python 3.11.15, Windows AMD64, 16 logical CPUs, sequential CPU, no GPU,
inference or affinity pinning. Detailed hardware was not freshly queried;
external host activity is uncontrolled. Benchmark 01 overlapped source-inventory
work and is retained as development evidence, excluded from the final rate.

Strength is **unmeasured**. No policy was trained or evaluated, no corpus team
was admitted, and there is no policy-only/search comparison or ladder result.
This is diagnostic correctness and export infrastructure, not a performance
replication of mikumiku37. All schedules, named diagnostic random channels,
selected-team cohort and benchmark settings are project defaults. No new author
details are disclosed by this work; `docs/SELF_PLAY_REPLICATION.md` remains the
source dossier for disclosed author information.

## Exact artifacts and commands

Use `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe` from the repository
root. The final build is `tmp/selfplay-p3h-build-final-01/build-manifest.json`:
envelope SHA-256 `063464dfa38113ff9a28e6d75cb6dfd2d70d6880ccec6e434618b0c98c6a3d40`,
file SHA-256 `57497a36a3659f661999b42254a10df5ab04d0aa6f2637c7bb4306e4439884b2`.
It binds sealed P3g, all generated/copied sources, static tables, compiler/linker
arguments, native test output and the DLL. No older build was overwritten.

Final campaign manifests are
`tmp/selfplay-p3h-{original,review,heldout,curated,fresh}-final-02/run-manifest.json`.
In that order their envelope hashes are:

- `9c000592d143c6675ae1794d699dade94ab42ac1206be8f42dd8a7d3d8c8a4e8`
- `deea1dee5da146de2f6419b5746d29248a365369772b3b77f44c19e76978d17e`
- `9122c131671600e5cc206746a1222ca198c05f88103a6d6a2c07cd8ee9c00a5c`
- `2d5aefbc0d356782b627c7561ae7b93bd685fdcb9b8943c4cf8e3df972b2be55`
- `aa323ae6a70d96e2d9822a5d3462d8291be3167f7e6a49d8dcd497b2ff459522`

Each manifest binds its exact schedule, frozen checker/oracle/actor adapter
sources, JSONL references, reference subprocess arguments/results and counts.
The start folder holds the pre-edit inventory, prior document copies, prior
release binding, prospective schedule and exact validation invocations/logs.
The release manifest is `tmp/selfplay-p3h-release-01/run-manifest.json`.

```powershell
$python = 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe'
& $python scripts/build_selfplay_knowledge.py --out tmp/NEW-KNOWLEDGE-BUILD
& $python scripts/check_selfplay_knowledge.py --build tmp/NEW-KNOWLEDGE-BUILD/build-manifest.json --out tmp/NEW-KNOWLEDGE-CHECK --games 64 --entry-cases 256
& $python scripts/check_selfplay_knowledge.py --build tmp/NEW-KNOWLEDGE-BUILD/build-manifest.json --out tmp/NEW-KNOWLEDGE-FRESH --schedule tmp/selfplay-p3h-start-01/fresh-schedule.json
& $python scripts/benchmark_selfplay_knowledge.py --run tmp/NEW-KNOWLEDGE-CHECK/run-manifest.json --out tmp/NEW-KNOWLEDGE-BENCHMARK
& $python scripts/audit_selfplay_knowledge.py --out tmp/NEW-KNOWLEDGE-AUDIT
```

The audit targets this checkpoint's fixed final evidence. Build/check/benchmark
outputs must be fresh workspace `tmp` directories. Exact final test arguments
and build-selection environment variables are in
`tmp/selfplay-p3h-start-01/validation-invocations.json`.

Development artifacts are retained and excluded from final gates. Build 01
stopped on a Windows text-encoding error before compilation; build 02 passed
36 Rust tests and the initial 64-game actor comparison. Final build adds the
fourth Rust test and an accurate admission rejection message. Original/curated
campaign version 01 passed; the three larger version-01 campaigns hit V8's
single-string artifact-writing limit before native comparison. Version 02 uses
JSONL, compares callback counts as well, and is authoritative. No simulator
mechanics or observation semantics were changed to resolve that storage limit.

## Continuation and preserved scope

The release audit verifies all 2,849 starting source files: 2,847 remain byte
identical and the two handoff documents retain their prior bodies. Nine new
files implement and document this milestone. Fourteen older releases, both
engine inventories (1,322 and 1,741 files), the 18 P2 runtime sources, source
teams, splits/training-only donors, regulation and unrelated helper/live work
are preserved. No commits, deployment, emulator input or public ladder play.
Keep the helper clean-build pause and offline/no-paid-compute limits.

Next implement an independently comparable canonical future-state contract,
covering future-relevant counters, callback/cache state and pending queues, then
complete chance traces/distribution checks including constructor/entry behavior.
The matching channel-10 boundary totals here do not certify all within-boundary
draws, complete stochastic equivalence or canonical future state. Apply the
unchanged team-admission gates to the same selected source teams only after
those contracts pass. Expand diversity after admission, not by substituting
teams to evade failures. P4/training is not authorized by this checkpoint.
This document is the requested milestone review/check-in.
