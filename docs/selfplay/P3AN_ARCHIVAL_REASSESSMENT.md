# P3AN — separate archival reassessment implementation

Implementation milestone, 2026-10-20. Full archival execution and independent
acceptance are pending. P3AL remains closed and failed. Training admission is
zero and playing strength is unmeasured.

This implements the separate route requested by P3AM_REVIEW.md. It reuses
historical execution and never presents it as fresh execution under the repaired
observer. It is a project validation design, not a disclosed mikumiku37 setting
or evidence of performance replication. The existing two-team domain stays fixed.

## Concrete implementation

`scripts/reassess_selfplay_archive.py` provides `freeze`, `benchmark` and `assess`.
The policy is `config/selfplay/archival_reassessment.json`; the two runtime
modules are `archival_contract.py` and `archival_reassessment.py` under
`src/doubles/selfplay/`. The original 170 production sources and pending active
basis are unchanged. The archival import closure adds five explicit files and
binds 175 sources, including scheduling, acceptance, statistical and integrity
validators. It uses `config/regulation.py` for the current format.

The separate freeze binds the exact P3AL failure release and original freeze,
all 384 results, commands, reference hashes and shard schedules, the complete
6,144-row schedule, four original journals, original 168-source capsule, native
build, accepted observer repair, original proof inputs, and runtime/statistical
dependencies. Header preparation checks reconstruct the original balanced
allocation and require precisely 96 ordered attempt-1 successes per lane.
Original source bytes are checked in their immutable capsules; current source
guards are not overridden.

Each archival worker deeply verifies every original shard artifact, complete
file membership, exact command/invocation/exits, native full comparison counters,
actor/journal/chance/flinch/restored counts, source capsule, errors and schedule.
It streams exact original reference lines and verifies their whole-file hash at
EOF. Missing, extra, repeated, substituted, incomplete or changed input fails.
Sample boundaries and unique words must match the original native receipt.

The Python port derives the exact accepted action-delimited annotation from raw
step logs and absolute log positions. It changes only `event.application`, keeps
the original context and raw window, and retains original line hashes, canonical
derived game hashes, per-event original/derived application hashes and locators.
The worker releases each game before parsing the next. It writes receipts and
small sampling outputs rather than copying the 54.9 GB of original references.
No simulator, native transition, new policy, seed or battle execution is invoked.

The unchanged sampler checks every application, including later and unsampled
opportunities. The unchanged evaluator retains all 22 cells, first-opportunity
selection, family correction, coverage and precision gates. Full assessment
requires exactly 384 shards, 6,144 unique complete games and 156,311 boundaries;
the existing 100,000-boundary floor also applies. The connected-source and rare
Protect arguments remain bound through the original reviewed basis and repair
preservation supplement. Statistical success does not change corpus admission.

`assess` requires a separately sealed
`independent-archival-reassessment-acceptance-v1` binding the exact candidate,
source digest, repair acceptance and unchanged requirements. It also binds one
exact new assessment destination, a worker count of one or two, and one attempt.
The production repair acceptance is rejected before reference parsing. An
existing output cannot be resumed, retried or replaced. Failures retain a durable
record with `partial_result_promotable=false`; all evidence remains on disk.
Even a passing archival verdict emits admission false and zero admitted teams.

## Execution boundary

No full reassessment is authorized by the P3AM production acceptance alone.
[P3AM_REVIEW.md](P3AM_REVIEW.md), requirement 6, says: "Obtain independent
acceptance of this concrete contract/implementation" before full execution.
This milestone prepares that review. The fixed benchmark is four predetermined
shards only, with no admission credit or full-family verdict. Neither benchmark
repetition nor the accepted 16-game replay is pooled into an archival family.

Before a later launch: independently accept the exact candidate and its bounded
evidence, check the single destination is unused and sources remain unchanged,
refresh available resources and the runtime estimate, then announce the exact
start/finish window. Run the one accepted attempt; on any failure preserve it
and stop. Do not alter gates, extend samples, reopen P3AL, select around failures,
or silently launch replacement battles. A fresh seed-disjoint prospective route
is the fallback if archival evidence cannot satisfy review.

The original failed verdict, active pending basis, helper/live behavior and
unrelated uncommitted work are preserved. No paid compute, ladder, deployment,
emulator input, external messages or automation activation is part of this work.

## Validation and measured costs

**288 targeted Python tests passed** on the final sources: 107 archival tests
and 181 attribution/statistics/production/source-binding/host regressions.
Strict tests cover corrupted bytes, missing/added/substituted files, incomplete
or duplicate partitions, native comparison counters, drift in each new source,
unaccepted/wrong acceptance, immutable attempts, and durable failure records.
No Rust code changed or Rust test execution is claimed for this milestone.
An actual `assess` CLI invocation with the production P3AM acceptance rejects
with the expected exit 1 before creating its output directory or parsing any
reference. This is retained as `gate-rejection-01`, a successful negative check,
not a failed full reassessment attempt.

Two sealed benchmark versions use fixed catalogue indices `[0, 128, 256, 316]`:
**64 distinct historical games / 1,718 boundaries**, 607,299,114 reference bytes.
Each version processes those same games once with one worker and once with two.
Thus there are 256 benchmark evaluations, not 256 independent games. Every
original artifact and reference byte in those selected shards verifies. All
application checks pass. Samples, all 22 statistical results, event receipts and
canonical derived game hashes are identical across encoders and allocations.
These small-family statistics are diagnostic and supply no admission verdict.

The initial streaming encoder took 71.653 s with one worker and 46.811 s with
two. Derivative hashing consumed 52.484 s of the one-worker pass. The final path
uses the already bound C JSON encoder with the exact same canonical settings,
buffering only one game's encoding. It took **23.834 s with one worker and
15.028 s with two**, including shard integrity and application work. Hashing in
the one-worker pass fell to 6.128 s. Observed two-worker processing improved
3.11 times over the original encoder; one-to-two-worker speedup was 1.59 times.
The measured two-worker rate was 4.26 historical games/s or 114.32 boundaries/s.
These are archival validation rates, not simulator rollout/training throughput.

The final header audit took 8.591 s. Exact outer command durations and component
timings are retained. Worker peak working set was at most **294,141,952 bytes
(281 MiB)**, versus about 249 MiB for the streaming version. The benchmark saw
16 logical CPUs, about 7 GB available RAM and about 199 GB free disk. It checks
worker memory headroom before each allocation; every later launch must refresh
available resources. Two workers are recommended. Keep at least 64 GiB free
disk and comfortably more than 2 GiB available RAM, with the machine awake and
plugged in during the single accepted attempt.

The original family contains **54,913,168,030 reference bytes** and 156,311
boundaries. The conservative cost model scales by the maximum games/boundaries/
bytes ratio (96), adds 25–100 percent processing margin, two header audits, and
a cold-I/O allowance at an explicitly **assumed**, unmeasured 100–200 MB/s.
This gives about **35–60 minutes with two workers**, or 55–90 minutes with one.
The cases ran in order `[1,2]`; cold cache was not controlled. Estimates are
provisional, not a finish guarantee. Refresh them and announce an exact start/
finish window after independent acceptance and before launching. Estimated new
annotation receipts are 1.27 GB; unchanged references are not copied. GPU work
is not justified here: the validator performs JSON/integrity/statistical work
and no neural inference. CPU serialization and bounded concurrency were useful.

The Python port was also checked against all **16 known-seed accepted observer
games / 382 boundaries / 7,454 windows**. Complete transformed trajectories and
samples match. Normalization is limited to standalone decimal wall-clock lines
and the exact observer callback stack location `8:3` to `23:3`. The original
failure is reproduced once and repaired; all 15 unaffected complete-game samples
retain identical selections, receipts and results. This is a subset of the same
64 historical games, not additional sample credit.

## Frozen evidence and continuation

Current candidate: `tmp/selfplay-p3an-contract-03/run-manifest.json`, SHA-256
`fcd2ac38b2ef2c61c60db384121b15e39a4ef16ccf0b430fa54b97f4f30b67c5`.
It binds 175 source files, the reviewed repair, all original identities and
unchanged gates. `contract-01` is a superseded metadata prototype; `contract-02`
is the preserved streaming-encoder benchmark basis. Neither was promoted.

Final bounded benchmark: `tmp/selfplay-p3an-benchmark-02/run-manifest.json`.
Baseline: `tmp/selfplay-p3an-benchmark-01/run-manifest.json`.
Exact cross-version equality, projections and assumptions:
`tmp/selfplay-p3an-start-01/performance.json`. Known-seed parity:
`tmp/selfplay-p3an-start-01/parity.json`. Test results and all command arguments,
stdout/stderr hashes, durations and durable exits are in the same start folder.
The final review release is `tmp/selfplay-p3an-release-01/run-manifest.json`.

Reproducible preparation commands use
`C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe` from the repository
root. Exact original invocations are retained under the start folder; the output
directories are immutable and must not be reused. `freeze-03` invokes
`scripts/reassess_selfplay_archive.py freeze --out tmp/selfplay-p3an-contract-03`.
`benchmark-02` invokes the same script with `benchmark --contract
tmp/selfplay-p3an-contract-03/run-manifest.json --out
tmp/selfplay-p3an-benchmark-02`.

`tmp/selfplay-p3an-start-01/acceptance-template.json` is **not accepted and not a
valid launch authorization**. An independent reviewer must inspect the concrete
implementation, source closure, input lineage, native completeness checks,
transform parity, negatives and measured costs, then issue a separate sealed
acceptance with the schema/fields enforced by `archival_contract.acceptance`.
The proposed single output is `tmp/selfplay-p3ao-archival-assessment-01`, workers
two, maximum attempts one. The reviewer may select another unused destination
before issuing acceptance. Do not edit this candidate or its historical inputs.

After acceptance, the full command is `scripts/reassess_selfplay_archive.py
assess --contract tmp/selfplay-p3an-contract-03/run-manifest.json --out
<exact-accepted-output> --acceptance <new-independent-acceptance> --workers 2`
under the project Python interpreter. A durable outer command record is required;
missing exits remain uncertain. Do not activate a monitor until an actual job
exists. Existing monitoring remains paused. On completion, independently verify
all 384 outputs and all unchanged gates, preserve the original failure, seal a
separate verdict, then obtain milestone review before explicit team admission.
Passing that work would avoid replaying 3.53 hours of historical battle execution;
it does not establish playing strength or automatically admit any team.

The first sealing audit stopped on an incorrect helper-only assertion of 1,741
engine files. That count belonged to another inventory; this build binds the
immutable reference inventory with 1,322 files. Both runtime engine verifications
passed exact membership and byte checks. The replacement sealing helper derives
its expected count and tree digest from that exact bound engine manifest. The
initial helper, nonzero command and traceback are preserved. No archival runtime
source, frozen candidate, statistical gate or scientific result changed.

**No full-family reassessment, new battle execution, active-basis activation,
training admission or long job occurred in this milestone.**
