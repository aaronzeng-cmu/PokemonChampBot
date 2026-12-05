# P3AU: three-team certification diagnostics

Completed 2026-10-21T12:41:35.253240-04:00. The additional three-team state, dependency, raw logging and
chance diagnostics pass. This is a source-bound preparation package, not a
complete capability/admission certificate or independent acceptance. Existing
two-team training admission remains2; new-team admission0; strength unmeasured.
No additional mechanics, teams, imputed spreads or model training were added.

## Implementation and source scope

The separate `build_selfplay_diversity_certification.py` forks the exact P3AT
build without editing its232 frozen sources. New helpers have distinct filenames.
The final freeze contains245 sources and preserves all232. Regulation still
comes only from `config/regulation.py`. Seeds, arguments, fixtures and validation
settings are project defaults, not disclosed author settings or a performance
replication.

- New native exports validate all six Tailwind effect fields, reject unknown
  conditions/keys/types/owners/ranges, and export retained state, callback state,
  constructor primitives, raw logs, dependencies, startup and semantic draws.
  These are trusted audit exports, excluded from actor/policy input.
- A new retained-field inventory classifies18 owned types/142 fields, including
  `CallbackState.sides`. Every side effect remains snapshot-owned; its original
  source/slot survive switching and fainting. The additional field/read argument
  and core reader ledger are bound in `diversity_certification_contract.json`.
- The1125-node selected static graph explicitly adds Tailwind's Condition,
  Aerilate, Salamence forms, Salamencite and both added moves. Runtime lookup,
  descriptor, prototype, value, function and cache-identity guards execute against
  the pinned engine. Full18-row sheet metadata replaces the old12-row table.
- Exact raw logging now handles `p1: p1`/`p2: p2` Side arguments for side start/end,
  while winner fields retain their source spelling. Every raw line and sent-log
  position compares, including OTS, constructor and all post-entry submissions.
- The old448-line conservative allowance plus at most two Tailwind expiration
  lines gives450 per atomic submission; post-submission backlog remains500 and
  the event backlog bound950 stays below the source exception threshold1000.
  Additional starts/failures fit existing Move allowances; Aerilate and High
  Horsepower add no emitting callbacks. These are conditional additional source
  arguments, not automatic reuse of old two-team proof acceptance.
- Original constructor/entry and post-entry PRNG operations execute unchanged.
  Diagnostics compare startup roles/words/seeds and every post-entry word, role,
  range and result. Wrappers and shared Dex guards are removed between games.

The three-team pool remains exactly the P3AT pool, including candidate
`60eea6afaf6c1c3895d816f55334a9caf2b86d4a10d9ca7c7dda02c50eb4a3a8`.
All six candidate spreads remain source-known. Historical complete-state,
dependency/logging/admission APIs stay refused by the diversity pool; the new
diagnostic APIs do not enable training. Active basis, corpus and learner
checkpoints are unchanged.

## Results and audit

**211 Python tests and98 Rust tests pass.** The combined Python suite includes
the new argument/guard/source-inventory tests and all169 previous adjacent tests.

The fresh source freeze predates execution and binds108 unique complete-game
cases. Their construction seeds are disjoint from P3AT's development and fresh
sets. All nine ordered pairings appear in both information modes;54 games each
use CTS/OTS and54 each use coverage/uniform policies. Sixty include the candidate
and48 use only the original two teams.

- Fresh: **108 complete games /1487 boundaries**, zero mismatches or cutoffs.
- Regression: **18 complete games /211 boundaries**, zero mismatches.
- Original engine without certification/PRNG wrappers: **18 complete games /
  211 boundaries**, exactly identical to the regression after removing audit-only
  fields. The source engine itself is unchanged.
- Every boundary also executes from an owned native snapshot, with actors,
  state, histories, rewards, retained metadata, raw protocol and chance checked.
- Audit reconciles1909 receipts across144 reference game executions and3818
  native boundary executions including restores. There are126 unique games;
  wrapper-off games repeat the18 regression cases.
- **1512 deliberate dependency mutations reject**, including Tailwind duration
  and callback cache substitutions and High Horsepower accuracy substitutions.
  These are126 games x12 distinct probes, not repeated per-boundary counts.
- Audit accounts for1677 constructor/entry draws and19261 distinct post-entry
  draws across the audited regression+fresh games, deduplicating interrupted
  prefixes by stream position. All observed roles/ranges/results match natively.
- Maximum observed event backlog527 and atomic submission52 lines satisfy the
  declared950/450 bounds. Post-submission backlog is separately checked <=500.
  Observed maxima do not by themselves prove the compositional bound.

The isolated High Horsepower gate passes **1222 controlled cases**, covering169
accuracy/evasion stage pairs, both No Guard modes, endpoints and all attainable
hit-threshold neighbors. It calls the pinned source `hitStepAccuracy` and native
`pm_accuracy` with the same explicitly injected u32 word. Zero-stage hit mass is
exactly1020054733/1073741824 under a uniform u32 input. Controlled fixtures are
not full battles, independent seed-distribution evidence or admission samples.
The argument depends on the bound integer-word mapping, not a seed-search result.

## Runtime and resources

Before launch, the108-game estimate was166.30s from the18-game probe.
The user was warned of2–5minutes plus audit before launch. Resource checks found
10.77GB available RAM,202.13GB disk and16 logical CPUs.

The fresh check took **184.70s** internally (185.48s including launch),
with63.64s source execution/capture and121.02s native replay plus
strict actor/metadata/protocol audits. This is0.585 complete validated games/s,
or8.05 unique reference boundaries/s. Each native boundary is replayed twice.
Its process tree used186.95 sampled CPU seconds and peaked at535.5MiB
sampled RSS. Sampling interval0.2s is not an exact peak bound. The independent
wrapper-off check ran concurrently in a separate CPU process. There is no neural
inference to accelerate with a GPU. Future long validation should first measure
balanced CPU lanes and actual comparison/serialization overhead under its full
proof workload; these are validation rates, not raw simulator or training speed.

No long campaign, paid compute, ladder, emulator input, deployment or messages to
others were started. No monitor or active child is intentionally left behind.
Only durable child command times are reported as execution time.

## Exact artifacts and recorded commands

- Build: `tmp/selfplay-p3au-build-03/build-manifest.json`.
- Source freeze: `tmp/selfplay-p3au-freeze-01/run-manifest.json`.
- Regression: `tmp/selfplay-p3au-probe-05/run-manifest.json`.
- Fresh: `tmp/selfplay-p3au-fresh-01/run-manifest.json`.
- Wrapper-off: `tmp/selfplay-p3au-crosscheck-01/run-manifest.json`.
- Isolated accuracy law: `tmp/selfplay-p3au-accuracy-02/run-manifest.json`.
- Final audit: `tmp/selfplay-p3au-audit-01/run-manifest.json`.
- Final release: `tmp/selfplay-p3au-final-release-01/run-manifest.json`.

The start folder records exact arguments, PIDs, actual exits, stdout/stderr,
timings and sampled resources. Completed output directories are immutable;
verification reruns must use fresh output names.

```powershell
$py='C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe'
& $py tmp/p3au-command.py build-03 scripts/build_selfplay_diversity_certification.py --out tmp/selfplay-p3au-build-03
& $py tmp/p3au-command.py tests-02 -m pytest -p no:cacheprovider --basetemp C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3au-pytest-02 tests/selfplay/test_diversity_certification.py tests/selfplay/test_native_diversity.py tests/selfplay/test_restricted_diversity.py tests/selfplay/test_restricted_runtime.py tests/selfplay/test_public_observation_regressions.py tests/selfplay/test_gen5_stream.py tests/selfplay/test_engine_inventory.py -q
& $py tmp/p3au-command.py accuracy-02 scripts/check_selfplay_diversity_accuracy.py --out tmp/selfplay-p3au-accuracy-02 --build tmp/selfplay-p3au-build-03/build-manifest.json
& $py tmp/p3au-command.py freeze-01 tmp/p3au-freeze.py
& $py tmp/p3au-command.py fresh-01 scripts/check_selfplay_diversity_certification.py --out tmp/selfplay-p3au-fresh-01 --build tmp/selfplay-p3au-build-03/build-manifest.json --schedule tmp/selfplay-p3au-freeze-01/fresh-schedule.json
& $py tmp/p3au-command.py crosscheck-01 scripts/check_selfplay_diversity_certification.py --out tmp/selfplay-p3au-crosscheck-01 --build tmp/selfplay-p3au-build-03/build-manifest.json --schedule tmp/selfplay-p3au-freeze-01/crosscheck-schedule.json
& $py tmp/p3au-command.py audit-01 tmp/p3au-audit.py
```

Failed probes are preserved: an audit-array name initially shadowed the action
encoder; shared Dex guards were initially not removed between games; a mutation
fixture initially tried to rewrite an already-frozen definition rather than its
cache identity. Fixes are in distinct sources/builds. They did not weaken runtime
guards or alter pinned engine/battle mechanics. Earlier build/source snapshots
and incomplete oracle outputs remain development evidence, not certification.

## Continuation and remaining gates

Review P3AT and P3AU as one expanded mechanics/certification-preparation package.
The new source argument ledger explicitly leaves the full connected future-state
proof open. Next bundle the old history/control/transport/constructor/payload/
forward/queue arguments under the new callback closure. In particular connect
Aerilate `typeChangerBoosted` on active/queued/last Move objects to actual future
read/reset paths, and close constructor/PRNG reachability arguments. The six
Tailwind fields are retained/compared; a lexical inventory and observed parity
are not an omission proof for every other source field.

Then declare and review prospective actual-mechanic coverage/precision/
distribution gates, including High Horsepower and Tailwind/Aerilate interactions.
Do not waive floors based on these samples or pool the isolated injected-word
fixtures with natural complete-game samples. Only after the connected contract,
statistical requirements and independent review may a new full campaign be
frozen. Warn and benchmark before a long run. Do not reuse the old two-team
acceptance for this build or issue third-team admission from this diagnostic.

Preserve this245-source package and all earlier failed evidence. Existing
two-team admission stays2, additional-team admission0 and strength unmeasured.
P3AQ/P3AR/P3AS learner integration also still awaits independent review.
