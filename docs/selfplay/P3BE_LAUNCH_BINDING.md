# P3BE one-use launch binding â€” 2026-10-22T23:53:27.083098-04:00

Fixed the P3BD review's P2 launch-approval reuse blocker. The v2 proposal is
prepared and self-reviewed, with no source acceptance, launch receipt, actual
host or fresh battle issued. Admission remains two teams; strength unmeasured.

## Repair

The launch receipt now chooses one immutable32-character lowercase hexadecimal
run ID. Its exact job and outer paths are derived under this workspace as
`tmp/selfplay-long-runs/<run_id>/job/job.json` and
`tmp/selfplay-long-runs/<run_id>/outer`. Both receipt and job bind that identity;
creation and every job read reject relocation, copied metadata or changed paths.
Resolved paths may not traverse junction/symlink aliases to another run. Resource
and announced-window records must bind the same run, not merely the proposal.
This is a project execution rule, not a disclosed author setting.

A shared directory keyed by the pinned launch-receipt SHA is claimed with an
exclusive mkdir before job creation. Its created.json is bound into the job.
An independent exclusive capture-started.json claim is written there before the
local marker, output directory or host spawn. The local marker binds this shared
claim. This prevents separate directories, concurrent processes, directory
restoration and an uncertain first capture from consuming approval again.
A crash before a claim finishes is retained as uncertainty, never repaired into
a retry. No code deletes or renews claims. Keep the claim registry and canonical
run records as evidence; they are not disposable scratch despite their tmp path.

Readiness and creation share the same unconsumed-approval preflight. Default
archival reads still validate the identity and claims after the launch window
expires; capture and host entry still enforce the approved window. Actual
assessment, host and final evidence carry the creation/capture bindings, and the
final audit accepts only the approved outer-command location. The complete
statistical conjunction and independent final-verdict requirement are unchanged.

Proposal, source acceptance, launch acceptance and job schemas are now v2; old
v1 approvals cannot authorize this repair. The original P3BD proposal and its
312 source capsules, failed review and all old evidence remain preserved. The
new closure still contains312 files: exactly the orchestration module, CLI and
their test file changed; all309 other source hashes are identical. Build, engine,
Dex, regulation switch, corpus, helper/live behavior and training admission did
not change. Existing search is still a foundation, not a performance replication.

## Executed checks

**292 targeted Python tests passed**, with133 long-controller tests and31 new
cases relative to the reviewed261-test suite. There were zero failures, errors
or skips. The suite covers the original arbitrary-directory reproduction,
unstarted copied and resealed jobs, mutated run IDs/paths, old receipt rejection,
thread races, two real Python processes racing the same capture claim, interrupted
creation and capture, restored unstarted job directories, consumed-approval CLI
readiness, and archival reads after expiry. Host Popen is mocked in these
regressions: at most one spawn attempt succeeds, with zero actual hosts/battles.
No native code changed and no new Rust or fresh-native campaign claim is made.

Standalone regression: the literal prior job-a/job-b creation pattern now rejects
both paths. One canonical job produces exactly one mocked host attempt; all copied
job, fresh output and repeated capture attempts reject. The regression also
confirms a readable archived job after expiry. Its exact executable harness and
JSON verdict are sealed; no synthetic receipt can pass the real proposal reader.

The new source-bound archival inspection reproduces **128 saved games /2,901
boundaries**,12,116 actor sides,6,058 proof states,3,456 dependency rejection
counts and56,261 historical words. Both sample files and both statistical files
are byte-identical to P3BD's saved inspection and reproduce the P3BC audit.
These are reused samples, not new statistical credit. The previously reviewed
paired256 executions/5,802 boundaries are carried forward by their sealed review;
this package does not claim another paired battle execution.

Every one of the1,024 eight-game headers, the complete8,192-case schedule,
allocation and source-obligation capsule has the same SHA as P3BD. No reserved
seed was consumed. All11 source obligations and every coverage/precision/
distribution requirement are unchanged. Both small-sample statistical verdicts
remain false. The operational claim/run roots are absent: only isolated test
fixture roots contain synthetic claims, and no production approval was issued.

Self-review found no further blocking finding within this tested repair scope.
It does not independently accept the complete current-pool connected future-state
or rare-Protect transfer arguments. The old selected rare witnesses still need
no further success-seed search; complete transfer review remains the major gate.

## Next major gate

Review the exact v2 proposal and one-use repair together with the complete source/
rare transfer arguments. Then bind the independent source acceptance; complete
any explicitly required bounded native integration; obtain separate one-instance
launch approval after fresh resources and an advance start/finish warning. No
launch is authorized here. Never create approval from the synthetic test fixtures
or remove retained claims to retry an interrupted attempt.

The measured P3BC four-lane host ratio remains1.558865x, with fixed-order/different-
weight limitations. Its4.38/11.26/22.52h planning scenarios remain assumptions,
not an approved ETA. This repair makes no acceleration claim. Refresh estimates
and announce the actual execution window before an approved long run. Training
admission stays two teams and playing strength remains unmeasured until separate
requirements are completed.

## Exact records

- New proposal: `tmp/selfplay-p3be-proposal-01/run-manifest.json`.
  SHA256 `164400ecca621e2a8a4764040a86153f998da66afa8efec0240ac0b4892286e6`.
  Source digest `0ba733c701be103abe042bafdba89b82cf7136962f63328046d6756e6e511f48`.
- Independent issue review: `tmp/p3bd-independent-review-01/review/run-manifest.json`.
- Focused regression: `tmp/selfplay-p3be-launch-reuse-regression-01/run-manifest.json`.
- Saved inspection: `tmp/selfplay-p3be-saved-inspection-01/run-manifest.json`.
- Exact invocations, stdout/stderr, actual exits, clocks and JUnit:
  `tmp/selfplay-p3be-start-01/`.
- Release: `tmp/selfplay-p3be-final-release-01/run-manifest.json`, including
  self-review, major-review request, source copies and preservation checks.

All Python work used
`C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe`.
The command records retain exact completed arguments. Future accepted execution
uses the CLI's v2 create/capture phases at only the receipt's canonical paths;
final-audit requires that capture's durable command.json and actual child exits.
