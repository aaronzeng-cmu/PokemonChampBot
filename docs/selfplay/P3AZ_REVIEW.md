# P3AZ independent review — 2026-10-22

**Accepted for the exact bounded four-lane benchmark.** The P3AY P2 timing finding is resolved; no new blocking finding was identified. This review does not execute the benchmark or approve the long campaign, complete source/rare-Protect transfer, new team admission, or learner scaling. Admission remains two teams and strength is unmeasured.

Reviewed release: `tmp/selfplay-p3az-final-release-01/run-manifest.json`, SHA256 `6b7381dec6a6470184167ea2fbe526758c8ba1f27ea772cf142c35938e5c38cc`.

Accepted proposal: `tmp/selfplay-p3az-four-proposal-01/run-manifest.json`, SHA256 `f6a39ad8a34346a61db12ab33c249712a00bd8d79ee961de965daad7258a2f30`.

## Repair assessment

The common parent timer now ends immediately after the host futures and executor finish, before serial auditing. It includes launch skew and automatic host assessments. The speedup calculation uses this `host_group_seconds` value against the unchanged paired host timings. Preparation, post-run strict auditing, final source verification, and orchestration through verification have separate explicit scopes. Complete CLI duration remains an external command measurement including final serialization and sealing.

The source delta preserves the exact allocation, four independent one-lane jobs, one attempt per shard, strict lane audits, complete trajectory/sample/statistic parity, and final source guard. The new proposal and acceptance schemas additionally bind the timing protocol. The explicit nonzero-child-exit check is consistent with the existing host failure behavior.

Controlled-clock regressions now report host10/audit20/source7/total37; increasing audit duration to80 leaves host10 and changes total to97. A preparation3/launch-skew2 case reports host12 and total42, while child maxima are4. These are synthetic regression results, not measured throughput.

## Independent checks

- **129 targeted tests passed in 24.86 seconds**, with no failures, errors or skips. Suites cover the repaired bridge, original authority gate, sparse coverage/full gates, and allocation repair. Results: `tmp/p3az-independent-review-01/tests.xml`.
- Verified current source hashes and frozen copies for all302 sources, and exact preservation of all300 parent entries. Only the new bridge and its test file are added.
- Regenerated the proposal through the real `prepare()` function into a fresh review directory. All non-artifact payload fields and every artifact content hash match the delivered proposal; only generated file locations/envelope differ.
- Verified the unchanged allocation and baseline bindings. Two-lane durations remain84.22261119997711s and88.84091549998266s, each32 games/696 boundaries.
- Checked724 distinct file versions/7,960,571 bytes in the new release binding walk, plus manifest verification of the referenced parent and baseline. The prior P3AY review supplies the full258-execution/6241-boundary evidence audit; this repair review does not claim another raw trajectory replay.
- Invoked the actual CLI without acceptance: exit1, expected rejection, and no output/job creation. Both earlier diagnostic/review records are rejected by the corrected authority check.
- No new battles, native build, Rust test execution, or performance measurement. Mock bindings inside explicitly synthetic regression artifacts were treated as mocks rather than real file references.

Review harness note: the first binding-walk attempt tried to open a synthetic `MOCK` reference from the controlled-clock package. The walker was corrected to distinguish these explicitly marked mock references. This is a reviewer harness adjustment, not a product finding or a relaxed real-evidence check.

## Acceptance scope and next action

The independent acceptance is `tmp/p3az-independent-review-01/acceptance/run-manifest.json`, using schema `independent-timed-four-lane-benchmark-acceptance-v1`. It binds this exact proposal, source digest and timing-protocol digest. It authorizes only the frozen32-case/four-lane benchmark with four-game shards and one attempt per shard; statistical/admission credit is zero.

Next, refresh CPU/RAM/disk and scoped process state, announce a short execution window, and run the corrected bridge once into a fresh output directory using this acceptance. Capture the full outer invocation, PID, logs, actual exit and complete command duration separately. Require all child exits, power release, strict parity and sealed outputs; preserve failures without retry or replacement. Use host-group duration for the lane comparison and report the other durations separately.

This benchmark still approximates the long workload: its shards contain four games rather than eight, and its interaction/uniform rows omit some long-plan team-pair and OTS strata. It cannot establish a long-run ETA or peak-memory bound by itself. A separately frozen representative check or a justified conservative allowance, complete source/rare-transfer review, and acceptance of the actual long controller/assessment/schedule/resources remain necessary before the8192-game campaign. No closed samples may be pooled or extended to obtain a passing verdict.
