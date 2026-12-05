# P3AY independent review — 2026-10-22

The bounded diagnostic evidence reproduces. One P2 finding needs correction before accepting the prepared four-lane benchmark for performance comparison. No four-lane execution acceptance, long-campaign acceptance, complete-contract transfer acceptance, or new admission is issued by this review. Existing admission remains two teams; strength is unmeasured.

Reviewed release: `tmp/selfplay-p3ay-final-release-01/run-manifest.json`, SHA256 `e6b35fe6833a2ca688211a3660d6aa54134da43bcdb98e08e8459bff8a6befee`.

## Finding: separate host execution timing from post-run auditing (P2)

`scripts/review_gated_selfplay_four_lane_benchmark.py:100–112` records its single `seconds` value only after all four `audit_eight` calls, sample/statistic equality checks, and the final source guard. The paired two-lane baseline instead records `run_host()` time and performs `audit_case()` afterward (`scripts/benchmark_selfplay_diversity_coverage.py:99`). The proposed four-lane result therefore includes extra serial audit work in the duration intended to inform the lane comparison. This can conceal a real execution speedup or exaggerate a slowdown. Taking the maximum of the four child durations would also omit launch skew and is not an adequate replacement for a common group timer.

Reproduced by calling the actual bridge `run()` with mocked jobs, a controlled clock, and no subprocesses or battles. Ten seconds of host-group execution plus twenty seconds of post-run auditing and seven seconds of source checking produces a reported duration of **37 seconds**. Reproduction and result: `tmp/p3ay-independent-review-01/timing_repro.py` and `timing-repro-02/result.json`. Existing tests exercise authority checks but do not cover this execution/timing boundary.

Fix in a separate source revision: capture `host_group_seconds` immediately after all host futures finish, before auditing; record post-run audit time and complete orchestration time separately, with explicit start/end scopes. Compare the common host-execution scope against the paired baseline, retain all strict auditing, and add a regression where audit duration changes without changing host duration. Rebind the bridge source capsule and obtain acceptance for that exact revision before running it. Preserve the current proposal and baseline evidence.

## Independent verification

- **437 tests passed**, no failures/errors/skips, in 64.83 seconds using the required Python environment. The initial reviewer command had a missing parent directory for pytest's basetemp: 354 passed and 83 setup errors, with no assertion failures. Its XML is retained; the corrected full rerun is `tests-02.xml`. This was a reviewer harness error, not a project defect.
- Verified **4,231 distinct file versions / 1,644,946,437 bytes**, including 59 recursively referenced P3AY manifests. Hash-checked older foundation bindings without recursively rereading the entire historical campaign. Verified the accepted 280 sources remain unchanged and the 298-source repair and 300-source bridge match their capsules.
- Regenerated the prospective schedules and allocations through the repaired reader. The original reader's benchmark-size refusal remains reproducible. The one-line repair passes the already-declared block size; it changes no seed, policy, threshold, or native code.
- Recomputed the main **192 games / 4,813 boundaries**, all boundary receipt reference hashes, selected historical applications, policy coverage and both statistical assessments. Execution and full-gate result files match the sealed assessment exactly.
- Recomputed both 32-game benchmark runs: **64 executions / 1,392 boundaries**, complete normalized trajectory parity, sample hashes and historical/extension statistics match. Independently compared the two profile-off games and their 36 boundary receipts with the enabled baseline.
- Total delivered evidence reconciles to **258 executions / 6,241 boundaries**, with 224 unique games. Review launched **no new battles**, no four-lane benchmark, and no long campaign. Saved-evidence verification took 100.70 seconds; it is not battle throughput.

The review scripts and results are under `tmp/p3ay-independent-review-01/`. No simulator or frozen implementation source was edited. No new native build or Rust test execution is claimed.

## Readiness and next steps

Sparse coverage is a real improvement within this separate diagnostic sample: Protect-27 has 26 eligible games, thaw 43, and the three combined cells 60 each. The historical assessment still fails eight coverage gates and nineteen precision gates; HH has only 38/1,000 eligible games, with 0.093631 half-width against a 0.025 limit. Five of the nine interaction floors fail in this sample. P3AX's passing interaction evidence is not pooled into it. All these failures reproduce.

The complete gate conjunction is useful preparation and remains fail-closed on the actual dataset. It requires execution floors, source and rare-Protect transfer review, benchmark review and fresh prelaunch evidence. Its pure decision function is not an independently authenticated launch or admission authority; the implementation explicitly reserves receipt integration for a future accepted revision. The 8,192-game plan remains a frozen proposal, not an executable accepted long-run contract or a guarantee of statistical success.

The benchmark preserves exact policy weights, but only approximates the long workload. Besides the documented four-game versus eight-game shard difference, its three interaction rows are CTS with team pairs `(0,0)`, `(0,1)`, `(0,2)`; its two uniform rows are CTS `(0,0)`, `(0,1)`. The long plan covers both modes and all ordered pairs for those policies. Keep this limitation explicit: the current paired sample can compare concurrency on those exact cases, but by itself does not establish long-campaign runtime or peak memory. A launch estimate should include a separately frozen check of the omitted strata and actual long-run shard size, or a justified conservative allowance.

Recommended sequence:

1. Correct and test the bridge's timing scopes; seal a new exact source-bound proposal. Keep historical evidence immutable.
2. Independently accept that bounded bridge, refresh resource measurements and announce a short window, then execute the fixed paired four-lane control with zero statistical credit. Separate execution, preparation and verification durations.
3. Use the measured result to choose concurrency. Scheduling alone has shown no speedup. Prioritize strict recursive comparison and repeated actor/DTO export costs; preserve equality semantics, mutation rejection and restored-continuation comparisons. Native stepping is already a small share, and this workload contains no neural inference to accelerate on a GPU.
4. Finish the complete source/rare-transfer review and bind the actual long-run controller, assessment, exact schedule, selected concurrency, resource evidence and prelaunch window into a separately reviewed launch package. Do not extend or pool closed samples to obtain a pass. Final verdict review and third-team admission remain subsequent gates; learner strength evaluation remains separate.
