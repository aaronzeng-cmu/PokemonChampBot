# P3AZ timing scope correction — 2026-10-22T14:13:51.665143-04:00

The P3AY P2 timing finding is repaired in a separate source revision. The new
302-source bridge is ready for independent bounded acceptance. No four-lane
benchmark or new battles ran; the 8,192-game campaign remains unapproved.
Existing admission is two teams, new admission zero, strength unmeasured.

## Implementation and timing boundaries

`scripts/review_gated_selfplay_four_lane_timing.py` preserves the old bridge and
its 300 frozen sources. It retains the same 32 cases, exact four-lane allocation,
four-game shards, one attempt, all strict audits, both statistical families,
final source verification and authority limits. The new proposal/acceptance
schemas require the exact proposal, sources and timing-protocol digest. Old
diagnostic or old bridge acceptance cannot authorize this revision.

`host_group_seconds` is captured immediately after all futures finish and the
executor exits, before any audit. Its common parent timer includes launch skew,
automatic host assessments, sampling and log flushes; it is never a maximum of
child durations. Only this scope enters the paired host speedup calculation.
Separate fields report preparation, post-run strict audit and final source
verification. Phase offsets and the exact start/end protocol are sealed.
`orchestration_through_verification_seconds` spans run entry through source guard;
it explicitly excludes final JSON writing and result sealing. The outer durable
CLI command receipt separately measures the complete command including sealing.
That receipt is required in the next bounded execution package; no misleading
generic `seconds` total remains in resource-and-parity.json.

## Validation

129 distinct targeted tests passed (230 executions across three recorded runs).
46 new tests cover independent timing costs, launch skew versus max-child time,
preparation boundaries, actual new-source drift rejection, authority scope,
failure preservation, audit/sample/statistic mismatch and invalid baselines.
Tests also cover the unchanged allocation reader, previous bridge and policy/gate
suite. Initial run:58 pass; expanded adjacent run:126 pass; final frozen new
tests:46 pass. The initial run has a pytest cache access warning; subsequent runs
disable that optional cache. No skipped/error/failed cases or new Rust execution.

Controlled-clock calls to the real orchestration reproduce 10 host +20 audit
+7 source seconds as host10, audit20, source7, through-verification37. Raising
audit work to80 changes total to97 while host remains10. A separate case with3
preparation and2 launch-skew seconds reports host12, total42; child maxima are4.
These are mocks, not observed throughput or execution authority. All synthetic
inner manifests live under clearly marked regression evidence.

The actual CLI rejected the new frozen proposal without independent acceptance
with durable exit1 before output/job creation. This is an expected negative test,
not a failed battle attempt. No host was launched. Successful tests, preparation
and synthetic regression all have durable actual exit0 records.

The paired baseline is preserved: strided-two84.22261119997711s and
balanced-two88.84091549998266s, each32 games/696 boundaries. Preparation rechecked
its sealed artifacts; the final audit recomputed both saved statistical families,
sample hashes and digest parity. No claim of new trajectory replay is made.
Original 258 executions/6,241 boundaries remain the independently reviewed
historical package, with no new sample credit here.

## Exact records

- Corrected source capsule: `tmp/selfplay-p3az-four-proposal-01/run-manifest.json`
  SHA256 `f6a39ad8a34346a61db12ab33c249712a00bd8d79ee961de965daad7258a2f30`.
- Preserved proposal: `tmp/selfplay-p3ay-four-proposal-01/run-manifest.json`
  SHA256 `ab31dd6db4a03a20aef5d7595aa7c6ec072f5243a8c74eac47f668d5616103a2`.
- Controlled clock: `tmp/selfplay-p3az-timing-regression-01/run-manifest.json`
  SHA256 `ecde358a7f12936971b8d5364cbba284fb1068ccfc5cf4de78f1299e22e6476a`.
- Invocation/PID/logs/actual exits/XML: `tmp/selfplay-p3az-start-01/`.
- Final sealed release: `tmp/selfplay-p3az-final-release-01/run-manifest.json`.
  Its audit, source bindings, preservation inventory and exact next-review
  requirements are included. Completion receipt is sealed after the finisher exits.

## Review and continuation

Independently accept schema `independent-timed-four-lane-benchmark-acceptance-v1` only for the exact corrected
proposal and timing/source digests. Then refresh resources and scoped process
state and announce a short start/finish window before the one 32-case four-lane
benchmark. Capture complete CLI time separately from the four measured phases;
require every strict parity check and actual exit. All statistical credit remains0.
No acceptance was self-issued and no future command has been executed.

The paired cases approximate the long workload. They use four-game shards,
while the long proposal uses eight; interaction rows are CTS pairs(0,0),(0,1),
(0,2), uniform CTS pairs(0,0),(0,1). A long ETA or peak memory claim requires a
separately frozen omitted-strata/actual-shard check or a justified conservative
allowance. Scheduling speedup is unestablished. Prior profiling still points to
strict recursive comparison and actor/DTO serialization, with native stepping
small; this pipeline has no neural inference for GPU acceleration. No performance
optimization or claim of performance replication is introduced in this repair.

After bounded benchmark review, the complete source/rare-Protect transfer and
actual long controller, assessment, exact schedule, chosen concurrency, resources
and prelaunch window still need separate launch acceptance. Preserve closed
samples; no extension, pooling, retries, third-team admission or learner scaling.
No paid compute, ladder, deployment, emulator input or messages were used.
