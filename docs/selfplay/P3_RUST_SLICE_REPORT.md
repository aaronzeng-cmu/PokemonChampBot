# P3a restricted Rust vertical slice

2026-10-11. The user authorized P3 after the corrected P2 milestone. The first
legal Rust slice is implemented, executable and ready for milestone review.
**Broad P3 remains open: zero of the 1,250 P1b training teams are admitted.**
The existing matrix search remains a search foundation; neither it nor this
restricted simulator establishes performance replication or playing strength.
No policy training, P4 work, paid compute, ladder play, live deployment or
emulator input occurred.

## Delivered code and scope

`tools/selfplay_fast/lib.rs` is an independent, dependency-free Rust CPU kernel
with dense typed state, stable numeric IDs, per-environment named chance,
separate public knowledge and native batch stepping. Python bindings produce
contiguous detached actor tensors. The public `FastBatchPool` adds independent
batch-reset results and stricter wire/input validation. The corrected P2 kernel,
observations and existing helper/live behavior are unchanged.

The synthetic legal matchup contains Annihilape, Banette, Chandelure,
Cofagrigus, Gardevoir and Sableye, with fixed inert-in-domain abilities, no items,
Hardy/male/level-50 sets, zero points, 31 IVs and Night Shade/Protect. Full
bring-four previews, explicit ally/foe targeting, priority/ties, fixed damage,
Protect chains, switching, faints, one/two-slot replacements, waits and natural
terminal wins are exercised. Sets were independently validated by the pinned
Champions simulator. The format always resolves from `config/regulation.py`.
Read `FAST_ENV_V1.md` for the exact actor/state/chance/error contracts.

Rust CPU plus Python bindings follows the plan's preferred direction. The
chosen species, moves, compact schema, hash-based chance controls, batch width,
seeds, confidence tolerances and workload sizes are project defaults. They are
not disclosed mikumiku37 implementation details. No 650×, 7k games/core/second,
author model size, author budget or author playing-strength result is reproduced.

Rust 1.90.0 GNU components were downloaded from the official distribution into
workspace `tmp`, with component SHA checks against the pinned channel manifest.
No global compiler, PATH or conda environment was changed. The build freezes
static dex data, compiler/linker hashes, exact commands, DLL, native test binary
and results. The fixed native core is 876 bytes plus complete history vectors;
snapshot copying includes that history and is measured rather than assumed O(1).

## Correctness evidence

The authoritative campaign is `tmp/selfplay-p3-diff-10/run-manifest.json`,
envelope `05d4572e6125a276f39057db1ebe3eaddc707f9304cf54ad1970a5cae889a1ba`.
It binds build 12, the original P3 runtime hashes, exact seeds/defaults, compressed
action tapes and the ordered comparison hash. Results:

- 100,000 checked transitions, 6,864 checked resets and 6,832 natural terminal
  games; 32 unfinished prefixes are explicitly recorded and excluded from
  full-game counts. No domain exit, decision-cap exit or mismatch occurred.
- 183,895 actor decisions and 72,296 completed turns. CTS and OTS each contributed
  3,416 terminal games; uniform legal actors contributed 3,413 and the diagnostic
  focus-foe heuristic 3,419. These are simulator exercises, not strength matches.
- 6,856 clone/restore/re-execution checks. Both actor histories/masks and trusted
  canonical state agree at checked boundaries. The oracle also checks pending
  nonterminal queues, Protect flags, stall counters, PP, ordering, public alias
  knowledge, accounting and rewards. Terminal queues cannot execute and are
  excluded from future-state equality while retained in discrepancy evidence.
- Two subsequent **native** action-tape replays each verified all 100,000
  transitions, all counts and terminal/prefix statuses. Their state-sequence hash
  is `e0b2b114bd5af658ec742478e8eed10f074d63b2d62be62af00b1c3f17bc4c40`.
  This replay proves native determinism on the immutable build; it does not
  re-run the 100k Showdown comparisons. Those belong to the sealed campaign.

Same integer seeds are not treated as RNG alignment. Both engines receive named
Protect outcomes and tie ranks. A separate distribution check matched 100,000
Rust/JavaScript draw values and compared seven primitive cases to the unmodified
pinned reference PRNG/callback: six Protect denominators and a two-way speed tie.
All passed the predeclared count tolerance `6*sqrt(n*p*(1-p))+1`, and frequency
difference tolerance `6*sqrt(2*n*p*(1-p))+1`. This tests those primitive frequencies,
not joint stochastic equivalence of the broader game or all multiway tie orders.
Artifact: `tmp/selfplay-p3-chance-01/run-manifest.json`.

**214 distinct targeted pytest cases passed, zero skips:** 99 existing self-play,
32 new native/binding/differential cases and 83 adjacent cases. Two additional
Rust tests passed, including transactional rollback on a trusted fixture that
would require Struggle. The initial full pytest attempt hit sandbox temporary
directory setup errors (95 passed/33 setup errors); workspace `--basetemp`
resolved them. The adjacent suite used the previously established offline
outside-sandbox route. Final test XMLs and exact commands are sealed in release 02.
The corrected P2 replay still verifies 240 transitions and all 16 final states.

Earlier failing runs remain diagnostic history. Differential testing found and
fixed Champions Protect PP (8), dead-ally failure events, failed Protect's absent
target, clearing stall on faint, terminal counter timing, and no-living-foe
retarget identity. The last case also required using foe slot zero, regardless
of the requested target. Two permanent legality-aware deletion-minimized
fixtures reproduce the latter failures on immutable builds 10/11 and pass on
build 12. Canonical adapter fixes for preview's pending start and terminal
stall duration are retained in earlier discrepancy evidence. No known mismatch
remains within the admitted domain; the counts are not exhaustive certification.

## Matched throughput measurements

The authoritative timing run is `tmp/selfplay-p3-benchmark-03/run-manifest.json`,
envelope `080417eeea3069cbb91088065742e058267c3d83639eb59c8e92707f094219ef`.
The earlier timing run overlapped stress work and remains diagnostic. Final
timings used fresh backend worker processes, batch width 32, one transition
worker per backend and three repeats of 128 full games per policy. The Python
caller and reference Node process both participate; configured engine concurrency
is one, not an assertion that V8/NumPy have no background threads.

Both backends run exactly the same seeds, choices and terminal game lengths,
and recompute/verify the actual diagnostic policy's actions on every boundary.
Timing includes complete event history, observations, NumPy projection, legal
pair enumeration, FFI/JSON transfer, actor inference, terminal resets and one
snapshot/restore per game. Trusted canonical-state audit serialization is omitted
from both timed paths. The reference still uses the complete corrected P2
transition/rollback/view machinery through the restricted compact adapter.

- **Uniform legal policy:** median 0.279848 seconds Rust versus 8.013201 seconds
  reference for 128 games, 2,300 transitions, 4,200 actor decisions and 1,750
  completed turns. **28.63×** speedup; 457.39 versus 15.97 games/s; 15,008.13
  versus 524.14 actor decisions/s; 6,253.39 versus 218.39 completed turns/s.
  Median-repeat batch-step p50/p95 is 3.049/3.757 ms Rust versus 84.862/110.082 ms
  reference. Actual batch occupancy falls as games finish; these are batch
  latencies, not single-environment latencies.
- **Focus-foe heuristic:** median 0.248486 seconds Rust versus 4.492384 seconds
  reference for 128 games, 1,436 transitions, 2,672 actor decisions and 952
  completed turns. **18.08×** speedup; 515.12 versus 28.49 games/s; 10,753.14
  versus 594.78 actor decisions/s; 3,831.21 versus 211.91 completed turns/s.
  Median-repeat batch-step p50/p95 is 3.011/3.522 ms Rust versus 77.895/102.715 ms
  reference.
- Cold adapter initialization plus first reset: about 12.4–12.9 ms Rust versus
  298–310 ms reference. Uniform-policy median repeat includes 17.29 ms of
  resets, 8.74 ms inference and 11.30 ms clone/restore for Rust, versus 229.99,
  12.59 and 425.27 ms for the reference. Heuristic inference alone consumes
  roughly 74–77 ms of the Rust run; it is included in the reported rate.
- In first-repeat memory samples, Rust Python RSS was about 43–44 MiB; reference
  Python reached about 51–53 MiB plus 280–288 MiB Node RSS. Windows process peak
  working-set counters also include startup: roughly 110 MiB Python, and up to
  299 MiB Node in those samples. These are process measurements, not per-battle
  allocations or precise memory attribution. Maximum two-actor tensor exports
  were 13,800 bytes uniform and 6,240 bytes heuristic. All repeats/raw samples
  are retained in the worker manifests.

Host: AMD Ryzen 7 7800X3D (8 physical/16 logical cores), 33,411,727,360 bytes RAM,
Windows build 26200, conda Python 3.11.15, Node 24.13.1. The installed RTX 4080
SUPER was not used for transition/policy work. Detailed hardware is sealed;
CIM inspection required the read-only outside-sandbox route.

The early 10× throughput target passes **for this restricted workload only**.
The measured speedup is not a broad-training rate or a performance replication.
Learned-policy inference, learned-policy game distributions, model training,
wall-clock training campaigns and playing-strength comparisons are unmeasured.

## Exclusions and next evidence gate

`tmp/selfplay-p3-coverage-01/coverage.json` binds the P1b train arm and exact
mechanics inventory/delta. All 1,250 training teams are excluded. Broad admission
still requires 274 species/forms, 372 moves, 189 abilities, 140 items, 51
conditions, the 965 unresolved callback requirements and transitive/off-corpus
interactions. The count is an outstanding broad inventory; narrow tests of
Protect do not certify its callbacks in every interaction. Holdouts were not
used to choose or train a policy; registry/donor bytes are unchanged.

General damage, spread/redirection, stat/status effects, weather/terrain/screens,
items, activating abilities, Mega, pivots, multi-turn/conditional moves, Struggle,
Perish and trapping remain unsupported. Known Struggle exits reject and roll
back; broad inputs fail before native reset. Training cannot scale on these
throughput results. All method/budget/performance replication labels remain false.

After the user's milestone review, continue P3 in the plan's mechanic-family
order, starting targeting/spread/redirection and general damage/stat modifiers.
Derive witnesses from the sealed P1b inventory/delta, including uncommon legal
cases. Keep the current slice as a regression/throughput baseline, widen admission
only after canonical differential and distribution gates pass, and remeasure
complete games with every new mechanic. Retain the corrected P2 oracle. P4 or
paid/public/live work is not authorized by this milestone.

## Exact local commands and preservation

All commands use `PokemonChampBot` Python. Use fresh output directories for new
runs; sealed evidence paths below are immutable.

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/build_selfplay_fast.py --out tmp/selfplay-p3-build-12
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/run_selfplay_fast.py --build tmp/selfplay-p3-build-12/build-manifest.json --out tmp/selfplay-p3-diff-10
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/check_selfplay_fast_chance.py --build tmp/selfplay-p3-build-12/build-manifest.json --out tmp/selfplay-p3-chance-01
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/benchmark_selfplay_fast.py --build tmp/selfplay-p3-build-12/build-manifest.json --traces tmp/selfplay-p3-diff-10/traces.jsonl.gz --out tmp/selfplay-p3-benchmark-03
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/replay_selfplay_fast.py --run tmp/selfplay-p3-diff-10/run-manifest.json --out tmp/selfplay-p3-replay-01
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/report_selfplay_fast_coverage.py --out tmp/selfplay-p3-coverage-01/coverage.json
$env:SELFPLAY_FAST_BUILD='tmp/selfplay-p3-build-12/build-manifest.json'
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -m pytest tests/selfplay -q -p no:cacheprovider --basetemp tmp/pytest-p3-selfplay-02 --junitxml=tmp/selfplay-p3-start-01/selfplay-tests-02.xml
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -m pytest tests/selfplay/test_fast_env.py -q -p no:cacheprovider --basetemp tmp/pytest-p3-fast-04 --junitxml=tmp/selfplay-p3-start-01/native-python-tests-04.xml
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u -m pytest tests/test_team_corpus.py tests/test_team_scheduler.py tests/test_simultaneous_search.py tests/test_joint_action_scorer.py tests/test_joint_slot_mask.py tests/test_state_fork_collector.py -q -p no:cacheprovider --basetemp tmp/pytest-p3-adjacent-01 --junitxml tmp/selfplay-p3-start-01/adjacent-tests.xml
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/audit_selfplay_fast.py --out tmp/selfplay-p3-release-02
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/audit_selfplay_fast.py --verify tmp/selfplay-p3-release-02/run-manifest.json
```

Release 02 freezes source, tests, DLL/dex, successful manifests, action tapes,
replays, hardware, minimized fixtures and relevant historical discrepancy/build
evidence. Its preservation audit requires all 2,741 unaffected starting source
files to remain byte-identical. Only the active handoff/continuation documents
change; their prior bytes were frozen before implementation. It also checks
the original P0/P1/P1b/P2 artifacts, P1b seals/donors, all 17 corrected P2 runtime
files, the clean 1,322-file engine and the untouched adjacent 1,741-file engine.
No commits were made. Evidence/builds/toolchain remain local ignored `tmp`
artifacts; preserve these directories when moving this working tree.
