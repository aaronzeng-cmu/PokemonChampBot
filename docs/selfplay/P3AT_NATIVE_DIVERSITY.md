# P3AT: first native team-diversity extension

Completed 2026-10-21. This package implements a separate three-team diagnostic
build. It adds Tailwind, Aerilate, High Horsepower and Salamence/Mega Salamence
for the exact next ranked training-only family. It does not admit the third
team, change the active basis, train a new model or measure playing strength.
The existing two-team admission and all 217 prior learner/runtime sources remain
unchanged. No independent P3AT acceptance is claimed.

## Exact candidate and implementation

The first new family in `tmp/selfplay-p3ap-diversity-07/ranking.json` is team
`60eea6afaf6c1c3895d816f55334a9caf2b86d4a10d9ca7c7dda02c50eb4a3a8`, family
`2102f4b6b4f523c53181a0eb3033b49c8679621e31d1b34920cc03604449cb0f`.
Its unchanged runtime hash is
`f30d89a11ebf9d4159766593a18500331742575541174f2d0085193f78dc2f6d`.
The training corpus records six known spreads, with source
`https://pokepast.es/6f64998d9a5b3573`. This package introduces no assumed spread.
The source team and provenance are included in the build. The exact team remains
Salamence / Gholdengo / Primarina / Rillaboom / Raichu / Incineroar, with original
slot order, move order, items, abilities, natures, points and IVs preserved.

`config/selfplay/native_diversity.json` pins the old diagnostic foundation and
this candidate. Regulation is read from `config/regulation.py`; there is no new
format switch. The selection, seeds, policies and validation workload are project
defaults, not disclosed mikumiku37 settings. This is mechanics/diversity work,
not a performance replication.

New implementation:

- `scripts/build_selfplay_native_diversity.py` copies the exact foundation into a fresh
  directory and applies unique checked source replacements. Old builds and root
  Rust files remain intact. Source hashes are checked across compilation.
- `scripts/selfplay_diversity_metadata.js` exports static pinned Dex metadata;
  the generic existing kernel supplies High Horsepower's damage and accuracy.
- `tools/selfplay_general/diversity.rs` owns Tailwind's side conditions, source,
  slot, effect order and four-turn lifetime through clones and snapshots.
  Speed modifiers combine before paralysis rounding, expire in source residual
  order, and stop applying to fainted holders. Aerilate supplies Flying typing
  and the source Q12 power modifier for the selected Normal move, Hyper Voice.
- The overlay extends Mega mappings, actor labels including Careful, legal
  allySide requests, source-target handling and persistent public side knowledge.
  Side events never create a Pokémon appearance.
- `src/doubles/selfplay/diversity.py` permits three exact diagnostic selectors.
  Training and historical complete-state/dependency/logging/constructor/queue
  certificates are unavailable through this pool. Historical proof JSONs are
  not copied into the final build; inherited ABI flags identify exports only.
- `scripts/check_selfplay_diversity.py` and its separate reference oracle compare
  complete games against the original pinned simulator, without the old two-team
  omission/instrumentation contract. The policy reads only actor DTOs. Reference
  reads assert they consume no battle RNG. A wrapper observes original post-entry
  `next()` calls; a separate run removes that wrapper entirely.

## Validation and precise limits

Final build: `tmp/selfplay-p3at-build-08/build-manifest.json`, SHA256
`ec9618ca3b262f52b7eb4121861d29ed3d8991950fbeea79d76ac925c06f1fa1`.
All **95 Rust tests** pass. **169 Python tests** pass, including new source-anchor,
selector, actor, isolation and admission-refusal tests, plus adjacent restricted
runtime, public observation, Gen5 and engine-inventory suites. The old retention
argument explicitly rejects the new retained side state.

The prospective source freeze binds **232 sources**, preserving the prior 217:
`tmp/selfplay-p3at-freeze-03/run-manifest.json`, SHA256
`06b0df94767424ea88d7c3deab00d6b0868e8c6d3595e17e2d6d49993c1681b1`.
Its full fresh schedule has 72 different construction seeds, disjoint from the
18 development/regression seeds. It covers all nine ordered team pairings,
36 CTS and 36 OTS games, and 36 coverage-policy / 36 uniform-policy games.
Forty games include the candidate and 32 use only the original teams.

- Fresh diagnostic: **72 complete games / 1,045 boundaries**, zero mismatches,
  cutoffs or unexplained exits.
- Frozen regression schedule: **18 complete games / 211 boundaries**, zero
  mismatches.
- Original-engine cross-check without the RNG wrapper: **18 complete games /
  211 boundaries**, identical to the regression reference trajectories after
  removing the audit-only word arrays.
- Every execution compares full P2 actor DTOs/public journals, independent JS
  and Python numeric actor encoders, projected battle/queue state, active speeds,
  owned Tailwind metadata, rewards and source RNG cursors. Audited runs also
  compare every original post-entry RNG word. Every boundary is replayed from an
  owned native snapshot, including actors, histories, metadata, state and rewards.

These are 90 unique games and 108 reference game executions, not 108 unique
games. There are 1,467 reference boundary executions and 2,934 native boundary
executions including restored continuations. The audit reconciles all 1,467
receipt records and the three run manifests. These comparisons are bounded
diagnostics, not a complete future-state omission or statistical certificate.

Fresh observed coverage: 60 Tailwind attempts, 48 starts, 40 ends, 12 failed
reapplications and four simultaneous side expirations; 21 boundaries with both
sides under Tailwind; 14 active paralysis/Tailwind contexts; 42 retained contexts
with its source off field and 55 with its source fainted. There were 44 Salamence
Mega evolutions and 51 Aerilate Hyper Voice attempts. High Horsepower's 118
attempts reconcile to 78 damage outcomes, 32 immunities, five Protect blocks and
three misses. These counts are coverage evidence, not distribution acceptance.

## Measured runtime and resources

Before the fresh run, resource checks recorded 16 logical CPUs, 10.60 GB available
RAM and 202.72 GB free disk. The 18-game probe took 20.47 s and projected 81.90 s
for 72 games. The user was warned of a 1–3 minute window before execution.

The fresh check took **97.24 s** internally, **98.05 s** including its Python
launcher: 11.45 s reference/capture work and 85.77 s native replay plus strict
actor/state audits. This is **0.740 complete validated games/s**, or 10.75 unique
reference boundaries/s, with restored native execution included in that time.
The sampled process tree used 98.17 CPU seconds and peaked at 463,482,880 bytes
RSS (442.0 MiB). The 0.2 s sampler is an observation, not an exact peak bound. The final fresh and
wrapper-off checks ran in separate concurrent CPU processes; each timing belongs
to its own recorded process tree.
The original-engine cross-check took 20.95 s. These are validation throughput
measurements; they are not raw native-engine speed or training throughput.

GPU acceleration has no direct use here because this diagnostic performs no
neural inference. For a larger validation workload, benchmark balanced independent
CPU lanes and comparison/export overhead first. Do not extrapolate these short
diagnostic rates into an admission campaign estimate without measuring its actual
proof and statistical workload. No long campaign or paid resource was started.
Only durable command durations count as execution time; reconnect gaps are not
reported as CPU or campaign runtime.

## Exact evidence and commands

Primary manifests:

- Regression: `tmp/selfplay-p3at-probe-06/run-manifest.json`.
- Fresh: `tmp/selfplay-p3at-fresh-02/run-manifest.json`.
- Original-engine cross-check: `tmp/selfplay-p3at-crosscheck-02/run-manifest.json`.
- Final audit: `tmp/selfplay-p3at-audit-03/run-manifest.json`.
- Final release: `tmp/selfplay-p3at-final-release-02/run-manifest.json`.

Commands used the PokemonChampBot Python environment. These are recorded completed
invocations; output directories are immutable and must not be reused:

```powershell
$py = 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe'
& $py tmp/p3at-command.py build-08 scripts/build_selfplay_native_diversity.py --out tmp/selfplay-p3at-build-08
& $py tmp/p3at-command.py tests-06 -m pytest -p no:cacheprovider --basetemp C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3at-pytest-06 tests/selfplay/test_native_diversity.py tests/selfplay/test_restricted_diversity.py tests/selfplay/test_restricted_runtime.py tests/selfplay/test_public_observation_regressions.py tests/selfplay/test_gen5_stream.py tests/selfplay/test_engine_inventory.py -q
& $py scripts/check_selfplay_diversity.py --prepare --schedule tmp/selfplay-p3at-schedule-fresh-01.json --repeats 4 --schedule-seed 320261023
& $py tmp/p3at-command.py freeze-03 tmp/p3at-freeze.py
& $py tmp/p3at-command.py fresh-02 scripts/check_selfplay_diversity.py --out tmp/selfplay-p3at-fresh-02 --build tmp/selfplay-p3at-build-08/build-manifest.json --schedule tmp/selfplay-p3at-freeze-03/schedule.json
& $py tmp/p3at-command.py crosscheck-02 scripts/check_selfplay_diversity.py --out tmp/selfplay-p3at-crosscheck-02 --build tmp/selfplay-p3at-build-08/build-manifest.json --schedule tmp/selfplay-p3at-schedule-crosscheck-01.json
& $py tmp/p3at-command.py audit-03 tmp/p3at-audit.py
```

The start folder contains exact invocations, PIDs, actual child exits, logs,
durations and sampled resources. Every final command exits zero. Source capsules,
generated Rust, executable/library bytes, case seeds, reference JSONL and comparison
receipts are sealed. The final release binds the report, preserved handoff and
continuation, preservation audit, commands and all result manifests.

## Preserved development evidence

Build/probe failures remain intact. The first metadata import exposed a Windows
encoding issue. Subsequent probes found missing target/nature labels, extra
Tailwind update draws, fainted-holder speed semantics and residual collection
ordering when both side conditions expire together. Final replay uses the same
18 regression cases without removing moves, choices, games or failures.

Early test runs retain test-anchor/CRLF failures, a sandbox temporary-directory
error and a deliberately bound `SELFPLAY_` environment switch that invalidated
the old capability fingerprint. The final combined suite uses a fresh workspace
basetemp and the accepted environment without that extra switch. No runtime or
admission guard was weakened. Audit01's derivative High Horsepower count included
two later burn ticks; audit02 excludes annotated residual damage and reconciles
all 118 outcomes. Battle samples, receipts and verdicts did not change.

The first final preservation attempt caught a filename collision with the
pre-existing P1b corpus builder. Its exact 17,010 original bytes were recovered
from the same project history and verified against the pre-task SHA256
`3d3fb0265b87e5e9d0d14f94594350ad95bcebfdd1cbc0738d6f821835283fce`.
The corpus builder's CLI passes. The native builder now has the distinct
`build_selfplay_native_diversity.py` filename, with a regression test protecting
the original. Build08 has exactly the same generated root Rust sources as
build07. Final source bindings, tests, regression, fresh replay and original-engine
cross-check were repeated under the corrected packaging. Earlier result/freeze
and incomplete release directories are preserved and superseded; their old
source-path bindings must not be used as the current workspace contract.
Recovery and packaging evidence are included in the final release.

## Continuation and review package

Review this implementation, all failed prefixes, source freeze, fresh results and
audit together. Continue with the exact three-team candidate pool, rather than
scaling the two-team learner. Next implementation should bundle retained-state
field/read/omission arguments for side conditions, Dex/format/rule dependency
closure, exact raw logging and bounds, constructor/entry/chance interactions and
prospective mechanic-specific statistical requirements. High Horsepower accuracy
and Aerilate/Tailwind interactions need gates; no distribution floor is waived by
the observed samples. Do not reuse two-team proof acceptance for this build.

Only after reviewed semantic and statistical gates should a new validation
contract/campaign and explicit third-team admission be considered. Keep the
existing active basis, two-team capability/admission and learner checkpoints
immutable. Keep prior P3AL failed evidence and all this package's failures.
P3AQ/P3AR/P3AS learner integration also still awaits independent review. Playing
strength remains unmeasured. No active job or monitor is left by this package.
