# P3i trusted future-state extension and ordered post-entry chance

2026-10-12. The separate P3i fork adds independent comparison of retained state
that earlier projections omitted, complete native snapshot auditing, and ordered
post-entry random-word traces. It fixes inactive cached-speed initialization.
**This is a partial future-state contract. P3 and training admission remain
incomplete: zero admitted teams, families, games and boundaries.**

## Implementation and exact scope

`tools/selfplay_general/future.rs` exports a trusted extension through `pfs_json`.
It compares all brought Pokemon's cached speed, active/started/fainted state,
gender, level, original item, nature, points, IVs, moves and supported volatile
durations/counters. Field data includes terrain duration and source, weather,
continuation chance counters and reward consumption. The existing independently
checked projection still compares HP, stats, forms, PP, status/freeze time,
boosts, move-action/Protect counters, last move, active/brought order, Mega use,
force switches and ordered pending actions with targets, speed and priority.
Complete journals, side components, DTOs and JS/Python/native actors remain
checked alongside this extension. None of these diagnostic truth exports feeds
a learner observation or actor.

The independent `selfplay_future_state.js` inspects pinned simulator objects.
It rejects unknown volatiles, dynamic side/field effects and unsupported
transformation, Illusion, trapping or unprocessed faint state. The simulator
retains `faintQueued` on already-fainted Pokemon; that flag is not itself a
pending faint callback. This guard was corrected during development.

A brought inactive Pokemon initially had native cached speed zero while the
reference retained raw speed. The new build initializes every cache from its
roster stats. Active speed updates, switching and faint cleanup keep the sealed
mechanics. The old projection sequence is unchanged on every reused schedule.
This is a retained-state initialization repair; it is not evidence of a new
playing-strength improvement.

`NativeFuturePool.future_trusted(index, kind)` returns the detached extension
(kind 0), complete native Debug state (kind 1), or consumed chance trace (kind 2).
Kind 1 includes every nested native field, journal, alias, knowledge object,
cursor, cache and pending action. Before and after each differential step, the
original and restored snapshot must have identical complete dumps. Both then
execute the same choices. Rejected steps preserve the complete dump. These are
native snapshot checks, not an independent simulator serialization comparison.

`config/selfplay/future_contract.json` inventories fields of ten native structs.
Tests reject added/unclassified fields. Its categories distinguish independent
extension/projection/actor checks from fields currently covered only by complete
native snapshots. This inventory is deliberately coarse: it does not constitute
a future-read proof or claim equivalence of every internal simulator field.

Ordinary requests reset diagnostic random counters before the next commit.
The extension represents effective continuation counters as zero there and
marks the reset explicitly; interrupted requests retain their actual counters.
Raw native dumps and ordered traces retain the unnormalized values. Constructor
and entry RNG are not covered by this post-entry trace contract.

Every consumed word in channels 7 (gameplay), 8 (queue sorting), 9 (residual
sorting) and 10 (other callback sorting) is recorded in global order with its
channel and occurrence. Kernel `draws_used` commits are instrumented; peeks and
zero-length consumption do not emit events. Ordinary commits clear the trace;
pivot/replacement continuations extend the same prefix. Snapshot-owned traces
must equal the independent reference trace exactly. Per-boundary compared words
include repeated interruption prefixes; unique consumed-word counts subtract
those prefixes. This does not yet compare semantic draw roles/bounds or prove
probability distributions.

The builder verifies/copies sealed P3h, applies bounded recorded transforms and
adds the extension. All earlier source modules/builds are preserved. The oracle
fork only imports the independent inspector, adds nature IDs and appends its
exports; the release audit proves that the original mechanics, choice policy
and chance coupling text is unchanged. The two original selected teams and
Mega items are unchanged. Regulation still comes only from `config/regulation.py`.

## Evidence and exact artifacts

Six final campaigns pass with zero errors:

- original: 64 complete games / 911 boundaries; 256 entry state comparisons.
- review: 256 complete games / 3,552 boundaries; 256 entry state comparisons.
- heldout: 256 complete games / 3,720 boundaries; 256 entry state comparisons.
- curated: 50 complete games / 688 boundaries; 50 entry state comparisons.
- priorfresh: 256 complete games / 3,470 boundaries; 256 entry state comparisons.
- fresh: 256 complete games / 3,612 boundaries; 256 entry state comparisons.

Total: **1,138 complete diagnostic executions / 15,953 boundaries**, plus 192 entry-only cases. Canonical extensions, ordered post-entry chance prefixes and complete raw native snapshot replay pass at every boundary. There are 1,330 entry extension checks, 183,070 unique consumed post-entry words and 245,823 compared prefix words. These are exact coupled comparisons, not independent statistical trials.

Full DTOs and native/independent JS/independent Python actors pass for 1,118 unpatched executions / 15,666 boundaries, comprising 31,332 later perspectives and the same number of cloned perspectives, 2,620 entry and 2,660 preview perspectives. Twenty patched executions / 287 boundaries retain 2,296 full-export and 1,188 journal rejections. Requests, side components, complete journals, rewards, duplicate reward rejection and prior channel-10 totals still pass.

The five reused schedules retain identical P3h numeric sequence hashes and counts. The new 256-game schedule was fixed before edits/outcomes with project RNG 2026101501; its independent four-word constructor seeds, gameplay seeds, permutations, bring orders, four team pairings and CTS/OTS modes are bound in `tmp/selfplay-p3i-start-01/fresh-schedule.json`, file SHA-256 `d499ef12d77c7e3542d76f64cf93d58f5f6ff2de6d5ffba64ba9fa4deb7dd85d`. It required no new correction and is now retained as a regression. Reused executions are not newly independent games or admission evidence.

**490 Python tests pass: 407 self-play + 83 adjacent, zero skips.** Twenty new tests include eight complete differential games, invalid export rejection, preview rejection, detached exports, native field inventory completeness, and unsupported reference-state rejection. Three new Rust tests cover peek/zero-consumption semantics, inactive speed initialization and hidden cache/trace snapshot ownership. Combined validation is **52 Rust executions / 44 distinct tests**: 40 combined, ten unchanged dispatcher and two unchanged P3a tests, with eight foundation duplicates. Fresh P3a remains 64 games / 1,906 boundaries. P2 replay verifies 240 transitions / 16 final states.

Development evidence is preserved separately: the first inspector guard incorrectly rejected the simulator's retained faintQueued flag; the first entry comparison found zero inactive caches and an inspector item-name lookup issue. `selfplay-p3i-dev-03` records eight entry mismatches; `dev-04` passes eight games / 89 boundaries after repairs. Dev builds 02/03 have 39 tests; final build 01 adds the inactive-cache regression for 40. Development reference failures/build attempts do not count as clean final evidence.

## Measured throughput and strength limits

Sequential CPU benchmark `tmp/selfplay-p3i-benchmark-01/run-manifest.json`: 64 games / 911 boundaries per repetition, one warm-up and three timed repetitions. Timed seconds: 18.994175600004382, 19.550498299999163, 19.611745000001974. Median **3.273574 diagnostic games/s / 46.597278 boundaries/s**. All timed sequence hashes equal `c6d8edadfa4f54ec32a4c7bb59dff052b563976a5bc69d446bcad5600676ce4a`.

Included: original set encoding/constructor RNG, ordered preview entry, both complete DTOs/native actors, canonical extension and ordered chance, trusted projection, journals, side components, rewards, transfer/equality and hashing, with one native execution per boundary. Excluded: build/load/reference generation/file I/O, complete raw Debug dumps, snapshot replay, independent Python actor encoding and policy inference. Validation campaigns had completed before timing; external host activity was uncontrolled. The benchmark records interpreter, Windows OS and logical CPU count. This is diagnostic throughput, not training throughput or a matched complete-policy speedup. Strength remains unmeasured.

## Reproduction, integrity and preservation

Use `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe` (Python 3.11) from the repository root. Exact arguments and test environments are in `tmp/selfplay-p3i-start-01/validation-invocations.json`; test/P3a command logs, XML and `run-validation.py` are adjacent. Native compiler/linker/test arguments are in the build's command JSON files; each campaign binds its independent Node command and reference JSONL. For reruns choose fresh output directories. Representative commands:

```powershell
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/build_selfplay_future.py --out tmp/selfplay-p3i-build-rerun-01
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/check_selfplay_future.py --out tmp/selfplay-p3i-check-rerun-01 --build tmp/selfplay-p3i-build-final-01/build-manifest.json --schedule tmp/selfplay-p3i-start-01/fresh-schedule.json
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/benchmark_selfplay_future.py --run tmp/selfplay-p3i-original-final-01/run-manifest.json --out tmp/selfplay-p3i-benchmark-rerun-01
C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/audit_selfplay_future.py --out tmp/selfplay-p3i-release-rerun-01
```

Final build envelope `9e73f7e50d8ada0680d39d7a264518c623a138c84877c24069731ac8dc279b6c`; file SHA-256 `7975df62033843b359869543172a735b43693765b6c9dc94411326e3aa4c567c`. Final run manifest bindings:

- `tmp/selfplay-p3i-original-final-01/run-manifest.json`: envelope `536b3f185afe3d210f36490c8ce21f12cb4de6011ec85d561c2f354f1d5f9184`; file `6832cba4671d301a08bce0513c7bfc11279779a1f435ea86cdd4d98bfcd4c02b`.
- `tmp/selfplay-p3i-review-final-01/run-manifest.json`: envelope `61cf5f5533edfa76d5dde1139170ea0724d7d1140bd170622ae7c4c7f9215ea9`; file `3b3869992959c35b0584f8c7c5dbda55ac289837a2b7f3f5ed97e777d133da7e`.
- `tmp/selfplay-p3i-heldout-final-01/run-manifest.json`: envelope `dc3b1aff1f07ef69f62338c988eff8424a800012bf0553867c50a955fd15436a`; file `fa354039c12ca5343a43b62ccbe24a554683ea3a37d807e7003222e9a73603ca`.
- `tmp/selfplay-p3i-curated-final-01/run-manifest.json`: envelope `c69bfd5ca241172e9e2657b2478d0eced00c0751b23fb4edde61c8dad87a6f5f`; file `46f61f95855fe83bd0895b2769c215d36b6978e51308ed1d5c7a0e824d6d9593`.
- `tmp/selfplay-p3i-priorfresh-final-01/run-manifest.json`: envelope `e904984953d31b0d1e0696fee95bdbfd15d41ce2d60d97dbd65cdeb159aa0905`; file `c4125dc457a0439747ec217691558b1ff669032478ef668b3903f5ca802eeb1c`.
- `tmp/selfplay-p3i-fresh-final-01/run-manifest.json`: envelope `33f98481bc4af3017767ebf6c627d77d5d87681db0480029dddd82e007f2b8c4`; file `56b9452f9952021d17f4d200421ad839a3ee6a1d159a4eced85b25b1794be0c5`.

Benchmark envelope `0fb879ac7ffde2869162e79f5b4b8470b6ed17faef3dcfbe09277c0612e989d1`; file `4a5f9c50ba72437cd66f1f5e1dba8254347df202db5f4d2305d8b2676e76ca9a`. Release: `tmp/selfplay-p3i-release-01/run-manifest.json`, with executable `scripts/audit_selfplay_future.py`.

The release auditor verifies all 2,856 unaffected files from the 2,858-file starting inventory, eleven additions, and two handoff prefixes retaining the entire earlier bodies. It rechecks fifteen prior releases, exact foundation/oracle transforms and source bindings, both engine trees (1,322 and 1,741 files), eighteen P2 runtime files, replay, Rust/Python results, benchmark and exact prospective schedule. Corpus, source teams/Mega items, split/donor seals, admission code, regulation and unrelated helper/live work retain their bytes. No commit was made.

## Remaining gates and continuation

Review this milestone before the next package. Keep training admission zero.
Finish independent callback startup/effect source/sourceSlot metadata, complete
pending queue/residual-progress semantics and remaining native field
classification with future-read justification. Constructor/entry chance must
be compared from actual consumption. Add semantic roles/bounds and prospective
distribution tests for accuracy, critical hits, damage, secondary effects,
Protect and multiway ordering; matching random words or boundary totals does
not replace those tests. Then run the unchanged >=1,000 complete-game and
>=100,000 checked-boundary admission gates with mechanics coverage and issue an
exact-team/opponent-pool certificate. Expand admitted diversity afterward.

The dossier's disclosed high-level self-play/search recipe remains distinct
from these project-default diagnostic schedules, state schema, coupling and
implementation choices. Playing strength is unmeasured. No performance
replication or matched trained-policy speedup is claimed. No P4/training, paid
compute, public ladder, live deployment or emulator input was authorized or
started. Preserve the helper clean-build pause.

