# P0 provenance and baseline checkpoint — 2026-10-10

P0 acceptance passed for the bounded offline inventory/reference diagnostic.
P1 and P2 have not started. The user requested a review and check-in after each
milestone; pause here for that check-in before starting P1. This is executable
provenance work, not engineering reproduction or a playing-strength replication.

## Implemented and reviewed

- `config/selfplay/p0.json`: bounded diagnostic recipe, explicitly project defaults.
- `src/doubles/selfplay/provenance.py`: canonical hashes, source/build manifests,
  hardware inspection, immutable-by-convention verified checkpoint copies,
  team-bound baseline inventory, mirrored schedule, and run-manifest writer.
- `scripts/audit_selfplay_p0.py`: complete offline audit entry point. Outputs must
  use a new directory under workspace `tmp`; old evidence cannot be overwritten.
- `scripts/selfplay_reference_probe.js`: target-format validation, full scripted
  games, separate phase/decision/turn/game counters, raw timing samples, loaded
  module inventory, and isolated source/build comparison.
- `tests/selfplay/`: provenance failures and real Node/Showdown diagnostic checks.
- `docs/selfplay/RUN_MANIFEST_V1.md`: exact schema and counting conventions.

Manual review found and corrected shared-object snapshot reuse in the new probe
and an incorrect expectation that upstream copies server config JSON into dist.
Repeated restores now parse fresh JSON, matching the existing bridge's transport
boundary. Rebuild comparison follows inspected `tools/build-utils.js`: transpile
TypeScript plus copy `data` JSON. New code has no live/helper call path.
Pre-existing source files were untouched; only new self-play files were added
before this report. Source manifests from audits 02/04 agree for every existing
file outside the new P0 implementation. No commit, reset, package installation,
simulator upgrade, model training, ladder connection or emulator input occurred.

## Exact evidence

Final measured run: `tmp/selfplay-p0-audit-04/`. Its `run-manifest.json` records
the complete invocation, resolved paths/config, source tree, dirty patch hashes,
engine/rules hashes, machine, frozen baseline objects and artifact hashes.

- Envelope SHA-256: `306d2f8409c7b059cb844b52390eefa950783acdf60d9f9faf3ca084bb2f8409`.
- Resolved config: `89b09a1a79dfff099995f3899d3ca2292fa128d810834ecd9557ddeeefea47c0`.
- Measured-run source tree: `73c00eda019f2dd21d31963d23f6d41b01d8d8d3a466eb8356bcbe66f1a0c16a`.
- Engine runtime/build tree: `1265659082693c95fcdf683a893ea3b763755ff145d8ce131863ff5f474e40fd`.

The source tree is captured at execution time; this report and the continuation
record were written afterward and do not alter the measured implementation.
Generated objects/rebuilt files stay in ignored `tmp`, not source control.

Run from `C:/Projects/Fun/PokemonChampBot`, using the dedicated environment:

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -m pytest `
  tests/test_simultaneous_search.py tests/test_joint_action_scorer.py `
  tests/test_joint_slot_mask.py tests/test_state_fork_collector.py `
  -q -p no:cacheprovider --basetemp tmp/selfplay-p0-unrestricted `
  --junitxml=tmp/selfplay-p0-regression.xml

& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -m pytest `
  tests/selfplay -q -p no:cacheprovider --basetemp tmp/selfplay-p0-tests-final `
  --junitxml=tmp/selfplay-p0-tests.xml

node --check scripts/selfplay_reference_probe.js

& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe `
  scripts/audit_selfplay_p0.py --out tmp/selfplay-p0-audit-04 `
  --test-report tmp/selfplay-p0-regression.xml `
  --test-report tmp/selfplay-p0-tests.xml
```

The last command is the exact completed command. To repeat it, select a **new**
output directory, for example `tmp/selfplay-p0-audit-05`. Its resolved-config hash
will change because output paths and invocation are part of the configuration.
The audit's isolated native build command is the Node probe invoked by that CLI;
it uses installed esbuild and writes `<run>/rebuilt-dist`, never the adjacent
checkout. Python needs no build step. Rust/Cargo, MSVC, GCC and nvcc were absent
from PATH; no native fast-backend build is currently demonstrated. Do not treat
CUDA-enabled PyTorch as evidence of an installed CUDA compiler.

Existing focused tests: **69 passed in 3.79 s**, zero failures/errors/skips.
New tests: **13 passed in 2.21 s**, zero failures/errors/skips. These groups do
not overlap: 82 tests total. Real Node/Showdown, snapshot restore, matrix adapter
and a complete diagnostic game executed. Both JUnit reports are copied into the
run and hashed. The initial sandboxed regression import stalled and was stopped;
the completed focused group used the handoff's outside-sandbox offline route.

## Simulator and baseline provenance

Resolved runtime format came from `REGULATION.doubles_format`. The selected
format uses Champions doubles with Flat Rules, VGC Timer and Open Team Sheets;
the complete rule table and dex counts are in `reference-probe.json`. P0 has no
actor, so its simulator-truth diagnostics do not establish CTS/OTS leakage safety.
P2 must implement that boundary explicitly.

Actual simulator HEAD is `aa6d5f0856d24679be8f5df167d1b528c2dcbd71`, package
`0.11.11`, with zero pin discrepancies. The existing adjacent `package-lock.json`
is dirty and is preserved and hashed; it was not silently normalized. The full
engine manifest covers 1,741 files and 58 observed loaded module/package entries.
All **425 JS/data-JSON comparisons** with an isolated rebuild match. Source maps
are hashed but are not the executable freshness comparison. Server runtime is
outside this evidence scope.

Six unique existing checkpoint contents were frozen: the two current BC/PPO
aliases and four historical registry models. All eight historical registry rows
match their declared checkpoint hashes. Four v1 rows also match their declared
fixed-team hashes; v2 rows remain scheduler-bound. Current aliases remain
explicitly unverified for team binding. No missing checkpoint was mistaken for
a zero-strength policy. `baselines.json` records all hashes and frozen paths.

`baseline-schedule.json` freezes eight BC-V3a versus historical-PPO development
games, four common-seed blocks with p1/p2 and bound teams mirrored. It is **not
executed**: P1 must validate historical bound teams under current rules, and P2
must supply the policy/environment adapters. It is not a sealed final schedule.

## Throughput and strength

Hardware: AMD Ryzen 7 7800X3D, eight physical/16 logical cores; 33,411,727,360 bytes
RAM; RTX 4080 SUPER, 16,376 MiB reported VRAM; driver 591.86. Python 3.11 in
PokemonChampBot; Node v24.13.1; PyTorch 2.12.1+cu126, CUDA build 12.6, CUDA
available on one device. OS, interpreter, executable paths, inspection commands,
errors and disk space are in `hardware.json`.

The single-process Node workload uses scripted Showdown `autoChoose`, scripted
preview, two explicitly engine-validated local teams, seeds 1701–1704 in both
team orientations, repeated 16 times. It includes creation and final snapshot
hashing. It is neither a random-policy benchmark nor the Python collector.

128/128 games completed, zero censored, in 1.286849 seconds: **99.47 games/s**,
**1,007.11 decision boundaries/s**, **1,740.69 actionable player decisions/s**,
and **596.81 completed turns/s**. Totals are 1,296 boundaries, 2,240 actor
decisions and 768 turns. Each of the eight unique seed/orientation blocks has
the same final-state hash across repetitions. This short warm diagnostic does
not establish sustained training throughput, multi-core scaling or robustness
across a broad corpus.

32-sample microbenchmark medians/p95: snapshot 0.180/0.208 ms; parse JSON plus
restore 0.493/0.717 ms; snapshot plus stringify 0.215/0.411 ms; restore plus one
auto-choice boundary 2.149/2.713 ms. Each includes four unmeasured warm-up calls.
Raw samples are preserved. Python IPC, own-perspective encoding, policy
inference, collection and PPO learning are unmeasured, not assumed free.

**Strength status: not measured.** Scripted diagnostic games and unit-test
success are plumbing evidence. No new policy, calibrated value model, comparative
win rate, internal Elo or external replication is claimed. The dossier's author
measurements (~7k random games/s/core and ~100k collection steps/s) describe
different workloads and counter conventions, so no speedup/deficit ratio is
inferred here. Our seeds, limits, schemas, schedule and build checks are project
defaults, not disclosed author implementation details. Training steps are zero;
no paid compute budget was inferred.

## Continuation

After the requested P0 check-in, continue with P1 in the implementation plan.
See `CONTINUATION.md` for the next executable work package and preserved gates.
