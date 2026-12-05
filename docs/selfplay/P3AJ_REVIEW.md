# P3aj independent review and next step

2026-10-18. P3aj completes the real production integration and implements the useful comparison/concurrency improvements from the previous review. The earlier false-readiness finding is fixed. **One source-binding gap must be repaired before accepting the integration and launching long validation.** No new battle-mechanics mismatch was found. Training admission remains zero and playing strength is unmeasured.

## Finding — bind the actual gate and validation dependencies [P2]

`src/doubles/selfplay/reviewed_validation.py:24` constructs the production source inventory from the old accepted inventory plus `EXTRA`. `production_campaign.py:13` now imports its schedule/history helpers and final `decision()` from `admission_campaign.py`, but that module is absent from the new 145-source contract. Consequently it is also absent from the production source copies and current-source checks derived from that inventory.

This affects real executed code: `new_schedule()` controls fresh schedule generation and `decision()` determines incomplete-schedule, clean-execution, game/boundary-floor and ordinary-family rejection. An ordinary later edit to those functions would not invalidate the reviewed source digest or trigger the current production source guard. The old admission wrapper explicitly bound this module; the new source inventory loses that binding.

A read-only probe substituted an incorrect hash for the current `admission_campaign.py` without modifying any file. `read_basis()`, real production `preflight()` and diagnostic readiness still passed; the guard requested that file's hash **zero times**. Long readiness correctly remained false because integration review is pending. Evidence: `tmp/p3aj-independent-review-01/source-probe.json`.

The same inventory omits three other runtime validation dependencies, also absent from the repaired native capsule:

- `src/doubles/selfplay/corpus.py`: implements the engine-manifest verifier called by production preflight.
- `scripts/audit_selfplay_transitions.py`: implements `source_check()` used by execution/result validation.
- `scripts/audit_selfplay_flinch_audit.py`: defines `FIELDS`, the required boundary-comparison counters imported by `validate_run()`.

Treat these as one incomplete dependency-inventory finding. Add the gate/helpers and runtime validators to the reviewed source inventory and copies; check the remaining directly invoked project-local validation dependencies rather than only adding the first missing filename. Rebind a new basis/source digest while preserving the old basis in its sealed capsules. Add negative hash-drift regressions proving that current readiness, freeze/run validation and assessment reject changes to these dependencies. Merely changing a contract flag or relaxing the key-set check is not a repair.

This review does **not** issue the `independent-production-integration-acceptance-v1` record yet. The observed diagnostic trajectories remain useful; this finding does not turn them into failed battle comparisons or authorize admission.

## Verified progress

The current checker returns historical acceptance intact, diagnostic freeze ready, and long freeze blocked on integration review. Its current diagnostic preflight agrees. The separate repaired build/original oracle routing, native capsule checks and unchanged 1,000-game/100,000-boundary requirements are present.

The full production benchmark has four genuine host/controller/assessment executions in 2,4,4,2 lane order. I reverified the benchmark, release and preservation manifests, each host and assessment, and all sixteen completed shard result manifests with the production result validator. Each case has 64 complete games / 1,569 boundaries and identical per-game trajectory hashes. Across repetitions that is 256 executions / 6,276 boundaries, but only 64 unique diagnostic games and zero admission credit. Host child exits are both zero, final seals are valid, and admission is correctly rejected for diagnostic status and insufficient floors. No old campaign was resumed.

Independent targeted testing passes **111 Python tests** across production integration, strict comparison, host behavior, execution and statistical-source binding. The four saved sample sets independently reproduce their exact 22-cell statistical results and agree across lane configurations; the small diagnostic family remains insufficient for admission. The prior reported full 1,792 Python / 91 Rust suite was not rerun here.

The lazy mismatch-path implementation preserves strict type checking and first-mismatch diagnostics in the reviewed tests. Balanced policy allocation gives every lane burn work and retains original global statistical order. The measured gains remain 1.659× for execution and 1.176× for the whole small benchmark case. Do not multiply those gains by the comparison microbenchmark gain.

## Correct the runtime diagnosis before optimizing further

The P3aj report says the controller deeply re-verifies prior attempts before each shard. The actual launch path calls `audit_attempts(..., deep=False)` at `campaign_execution.py:328`. It does re-read and hash prior invocation/command/log/result-manifest records; it does **not** deeply rehash every prior reference artifact there. Final status/assessment still uses deep verification. Metadata work grows with the prefix, but its cost should be measured separately from deep auditing.

A bounded read-only timing check on the two-shard lane measured:

- `read_basis()`: 0.272 seconds.
- `read_header()`: 4.153 seconds.
- Prior-attempt shallow audit: 0.0117 seconds.
- Prior-attempt deep audit: 0.454 seconds.

These are single warm local observations, not confidence intervals or a full-run extrapolation. An additional profile put 3.419 of 4.331 instrumented header-check seconds in `verify_engine_manifest()`. That verifier builds and hashes a complete engine inventory, then resolves and hashes its recorded files again. Repeated engine verification, Windows path operations and nested header/preflight calls are therefore concrete targets; the benchmark alone does not establish that progressive prior-result audits dominate.

The basis reader also rehashes about 79.4 MB of historical review evidence and 27.6 MB of repaired-build artifacts each call. Its measured cost is much smaller than engine verification in this probe. Optimize in measured order. If consolidating repeated verification, preserve exact membership/content checks, path containment, before/after source checks and final evidence verification. A cache based only on path, mtime or an assumed unchanged directory would weaken those guarantees. Changes to validator semantics or source bindings require review before a new freeze.

## Recommended next work

1. **Close the source-binding finding first.** Expand the runtime dependency inventory, rebind it and run focused negative-drift tests plus current production preflight. Keep the repaired DLL and battle semantics unchanged.
2. **Measure the full-size control-plane cost without starting new admission games.** Separate engine/source verification, prior-record checks, final deep assessment and statistical replay. Use retained data for bounded profiling and label any synthetic prefix-size extrapolation. Correct the deep-versus-shallow description. Optimize the dominant redundant work only if the measured runtime warrants it; another simulator rewrite or GPU port is not the next step.
3. **Recheck the real path after the repair, then record integration acceptance for the exact resulting sources.** Use a bounded production diagnostic with the unchanged admission floors; it should execute cleanly and be rejected for insufficient size/diagnostic purpose. Do not silently reuse benchmark games as admission samples.
4. **Prepare the genuinely fresh long validation.** Freeze new seeds excluding every old schedule, including unexecuted rows and all diagnostic seeds. Retain balanced four-lane allocation, 6,144 games, all 22 statistical gates and no retries/replacement/pooling. Before launch, give the user the runtime range and finish window, CPU/GPU assessment, free-disk/RAM assumptions and awake-machine requirements. No campaign was launched in this review.

The current benchmark suggests approximately 51.5 GiB of shard-result storage at 6,144 games, before additional evidence and variation. The plan keeps a 64 GiB free-space reserve; roughly 242 GiB was free during this review. The sampled four-lane RSS peak was 2.79 GiB in the existing benchmark, not a guaranteed peak for longer games. GPU capability remains relevant to later neural training/inference, not this validator.

After successful complete validation and its review, the next substantive project phase is certified team diversity and training/collection integration, followed by held-out playing-strength evaluation. The present exact two-team validation slice does not yet replicate the authors' bot performance.

Evidence: `tmp/p3aj-independent-review-01/review.json`, `source-probe.json`, `tests.xml`, `statistical-replay.json`, `header-profile.txt` and the sealed review `run-manifest.json`. This review changed no production code, contracts or historical verdicts.
