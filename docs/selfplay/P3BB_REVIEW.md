# P3BB independent review — 2026-10-22

**Accepted for the exact bounded paired benchmark. No new blocking finding.** The P3BA measured basis reproduces, and P3BB proposal-02 resolves the previously identified workload gaps for this challenge sample. No benchmark or new battles ran during this review. Admission stays at two teams; strength is unmeasured.

Current release: `tmp/selfplay-p3bb-final-release-02/run-manifest.json`, SHA256 `ec4531545fccd7a33f1e2d152539bee34f3b2669896341ca2249cfedf6e63871`.

Accepted proposal: `tmp/selfplay-p3bb-representative-proposal-02/run-manifest.json`, SHA256 `aeb6eb1897bafa5aa085095568d6bdd23c079d36b54b9ef3fdf6cf5e7a68e3e1`. The superseded proposal-01 is not authorized by this acceptance.

## Implementation and proposal review

The exact schedule contains128 unique fresh construction seeds,64 CTS and64 OTS games. Both interaction and uniform cover all18 mode/ordered-team-pair combinations exactly once; all other policies cover both modes. The9,089 excluded seeds include the unlaunched long proposal, so the new sample does not consume that holdback. Schedule, coverage, exclusions and allocations match proposal-01 exactly.

Both configurations use eight-game shards. The two-lane case uses one unchanged two-lane controller over128 games; the four-lane case uses four unchanged one-lane controllers over32 games each. The paired run therefore comprises256 executions,32 single-attempt shards and five hosts. Each configuration checks the entire128-game union, both selected-sample families and statistical outputs, and complete normalized trajectory equality. Existing runtime caps and strict comparisons remain intact.

All309 current source hashes and capsule entries were checked; all307 first-proposal and302 parent sources are unchanged. The scoped bridge's function ASTs match the first bridge. Its changes bind the v2 schema and accurately describe per-configuration timing. The common host timers end before auditing and include executor launch skew; shared preflight and final sealing belong to the complete external command measurement. The isolated comparator is included as reviewed experimental source, but is not imported by the active runtime or benchmark execution path.

The real preparation function regenerated the proposal into a fresh review directory. All non-artifact manifest fields and every artifact content hash reproduce exactly. Actual CLI invocations with missing acceptance and the old32-game acceptance both exit1 before output creation. The v2 acceptance binds the exact proposal, source digest, timing protocol and reviewed P3BA basis.

## Independent evidence

- **275 targeted tests passed in28.70 seconds**, no failures, errors or skips. This includes both representative bridge versions, timing/authority checks, comparator equivalence, strict comparison, sparse coverage and allocation repair.
- Rechecked2,824 distinct file versions/201,885,415 bytes through the new package binding walk, including31 BA/BB manifests and completion records; separately verified referenced manifests and runtime sources. The scope is this review package, not a reread of the entire historical campaign.
- P3BA's32 games/696 boundary receipts, complete normalized trajectories, selected samples and both statistical families reproduce against the preserved baseline. Reconciled696 restored boundaries,1,456 proof states,2,912 actor sides,864 dependency rejections and13,923 historical application observations. All four host/controller/assessment completions, eight single-attempt shard commands and four power releases verify.
- P3BA timing scopes reconcile: host72.8694378s, complete CLI118.9448829s; the host-only ratio against balanced-two88.8409155s is **1.219179x**. This is an observed result on one fixed earlier workload, not a general concurrency speedup or long-run bound.
- Reran the unchanged offline comparator experiment in fresh review output. Its equivalence result reproduces exactly:224 saved games,5,733 startup/boundary frames,5,509 receipts,2,183 negative mutations and zero first-difference mismatches, including the same deterministic timing-payload digest. No native re-execution occurred.
- Recomputed the original isolated median ratio from the eight saved trials:1.0305266x. The review rerun gave approximately1.0502x, also only an isolated comparator measurement. Neither establishes pipeline benefit. Keeping the candidate out of production is justified; no comparator integration is accepted.

Evidence and scripts: `tmp/p3bb-independent-review-01/`. No frozen implementation or historical evidence was modified. No new Rust build/tests, learner execution, or playing-strength evaluation is claimed.

## Bounded acceptance and next step

Acceptance: `tmp/p3bb-independent-review-01/acceptance/run-manifest.json`, schema `independent-representative-eight-game-benchmark-scopes-acceptance-v2`.

It authorizes only the frozen128 cases repeated once at two and once at four lanes: at most256 executions, four lanes, eight games per shard and one attempt. Statistical/admission credit remains zero. Refresh resources and scoped process state, announce the execution window, then invoke `scripts/review_gated_selfplay_representative_scopes.py run` with proposal-02 and this acceptance in fresh output. Capture the full external invocation, PID, logs, actual exit and complete command duration. Audit all32 shards, five hosts/assessments, power releases and exact paired parity before using the result. Preserve any failure without retry, replacement or partial promotion.

The128-case challenge weights differ from the8192-game plan. Both-mode/pair coverage and actual shard size improve the evidence, but do not make the aggregate duration an unbiased long-plan estimate or the sampled RSS a worst-case bound. The fixed two-then-four order also leaves caching and system-load effects uncontrolled. Report the observed paired result with those limits, use conservative workload/resource estimates, and keep host, preparation, audit, source verification and complete CLI durations distinct.

After the paired benchmark, use its evidence to choose concurrency and finish the long-run launch package. Complete source/rare-Protect transfer, the actual long controller/assessment/exact schedule, fresh resource/window review and separate launch acceptance remain open. This review grants none of those, no third-team admission, and no learner scaling. Closed samples cannot be extended or pooled to manufacture a pass.
