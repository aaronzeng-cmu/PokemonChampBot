# P3BA accepted bounded four-lane benchmark — 2026-10-22T15:10:49.184832-04:00

The single accepted 32-game four-lane benchmark completed and passed its full
post-run audit. All 696 boundaries, complete normalized trajectories, historical
application samples and extension samples/statistics match the preserved paired
two-lane baseline exactly. All exits are zero and all power requests released.
The 302 frozen sources, native build, active basis and regulation are unchanged.

This is diagnostic throughput evidence. Playing strength remains unmeasured,
admission remains two teams, and new admission/statistical credit are zero.
The 8,192-game campaign remains unapproved and unstarted.

## Accepted execution and advance warning

Independent authority: `tmp/p3az-independent-review-01/acceptance/run-manifest.json`
SHA256 `6d565841122fd4fb8474ed94077405bffbd5a683e697d8fb5e7d3685d3cfa818`. Exact proposal:
`tmp/selfplay-p3az-four-proposal-01/run-manifest.json`, SHA256
`f6a39ad8a34346a61db12ab33c249712a00bd8d79ee961de965daad7258a2f30`. One invocation only, four independent
one-lane jobs, eight games per job, two four-game shards per job, one attempt.

Prelaunch resources at15:04:12 EDT on2026-10-22:16 logical CPUs/8 physical cores,
12.7% sampled CPU,7.62GiB available RAM,180.85GiB free disk. Scoped Python/Node
self-play inventory had no processes and no inspection errors. Launch receipt
binds resources, the capture wrapper, exact arguments and acceptance.

Advance notice announced around15:05 EDT start and initial completion by15:10,
with a2–5minute estimate. Actual outer child started15:04:44 EDT and completed
15:06:43, inside the announced approximate window. Read-only metadata checks
were used during execution; no tests or broad preservation scans ran concurrently.
One sandbox PID inspection returned no visible tree while durable lane records
continued advancing; no process death was inferred and nothing was restarted.

## Measured timing scopes

- Common four-host execution: **72.869438s**.
- Preparation/review checks/job creation: **30.616097s**.
- Serial strict post-run audit/parity: **12.225307s**.
- Final source verification: **0.208415s**.
- Orchestration through verification: **115.919257s**.
- Complete outer CLI including import/serialization/sealing: **118.944883s**.
- Separate final read-only audit command: **22.314795s**.

The host timer includes launch skew and automatic host assessments and ends
before serial auditing. Phase offsets and exact scopes are in
`resource-and-parity.json`; actual outer timing is in `benchmark-01-command.json`.
The final audit and report preparation are outside benchmark throughput.

Against unchanged host-only baselines: balanced-two88.84091549998266s gives
**1.219179x** observed speedup and
17.98% less host wall time.
Strided-two84.22261119997711s gives
1.155802x.
Four-lane throughput is0.439142games/s or
9.551329boundaries/s with full checks.
This is one fixed case-set comparison against earlier baseline measurements;
there are no repeated randomized performance replicates or variance estimate.

Lane host durations:47.726349,49.133085,67.037100,72.665403s. Common parent duration
is72.869438s, so launch/exit skew is retained. Peak sampled aggregate child RSS
was2,621,718,528bytes(2.442GiB); the outer whole-tree peak including bridge was
2,758,320,128bytes(2.569GiB), sampled every0.2s. These are sampled observations,
with no claim of an absolute peak-memory bound for the long workload.

## Complete verification

Four host/assessment seals and all eight shard seals verified, exact schedules
and source/build bindings checked. Controller/assessment/host outer exits and
shard actual exits are zero, every attempt is1, and all four temporary power
requests are released without persistent setting changes. No retry, replacement,
sample extension, new seeds, native rebuild or Rust execution occurred.

Reconciled32 complete games,32 previews/entries,696 live and696 restored boundary
comparisons,1,456 proof states,2,912 actor sides,864 dependency mutation
rejections and13,923 actual historical application words. The audit reread every
normalized trajectory and boundary receipt and recomputed both statistical
families. Collection/parity passes. Historical and extension validation verdicts
remain false, exactly as the small paired baseline; they confer no sample credit.
The32 benchmark cases repeat existing fixed cases; no new unique case was added.

Prior independent129 tests are the accepted source-validation basis; this package
adds no runtime source changes and does not claim a new pytest rerun. It validates
the actual production execution, complete receipts, strict audits and timing.

## Acceleration and continuation

Four lanes show a modest improvement on the accepted fixed cases. Their unequal
lane durations still leave workload imbalance. The combined process profile sums
strict comparison49.196437s and inclusive JSON export36.512106s, including native
actor JSON25.597141s. Native step1.187010s and restore0.716141s are smaller.
These process-local wall sums overlap; API export includes some FFI work, so they
must not be added into a disjoint total or divided into host wall time as shares.
Strict recursive comparison and repeated actor/DTO export remain the clearest
optimization targets. This validation path has no neural inference workload for
direct GPU acceleration. No performance-replication or playing-strength result
is claimed.

The sample uses four-game shards versus the long proposal's eight. Interaction
rows cover CTS pairs(0,0),(0,1),(0,2), uniform rows CTS pairs(0,0),(0,1); long
plans include both modes and every ordered pair. This run establishes neither a
long-run ETA nor its peak-memory bound. A separately frozen representative check
or justified conservative allowance is still needed, followed by complete
source/rare-Protect transfer review and acceptance binding the actual controller,
assessment, schedule, chosen concurrency, resources and prelaunch window.

Next milestone is independent review of this measured benchmark and the choice
of representative/optimization preparation. No additional battles are scheduled.
Do not rerun this output or pool/extend closed samples. Long launch, third-team
admission and learner scaling require separate acceptance. No paid compute,
ladder, deployment, emulator input or messages were used.

## Exact artifacts

- Prelaunch capsule:`tmp/selfplay-p3ba-launch-01/run-manifest.json`.
- Execution:`tmp/selfplay-p3ba-four-benchmark-01/run-manifest.json`
  SHA256`a2a5fdeb72629c66c941b77062c8cd89db1164d234cb3f8398b4658ba3bf5629`.
- Audit:`tmp/selfplay-p3ba-final-audit-01/run-manifest.json`
  SHA256`d6231e59fa7fb7d8eac462646ec6efc8310762e172c8efde50f5490ea695aab2`.
- Actual invocation/PID/logs/exits:`tmp/selfplay-p3ba-start-01/`.
- Final release:`tmp/selfplay-p3ba-final-release-01/run-manifest.json`.
- Post-finisher completion:`tmp/selfplay-p3ba-completion-01/run-manifest.json`.

The release includes report/handoff snapshots, preservation inventory, exact
command captures, helpers and a concrete continuation record. All prior handoff
bytes are retained as a suffix; unrelated uncommitted work is preserved.
