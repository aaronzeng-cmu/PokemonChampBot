# P3BD independent review — 2026-10-22

**One P2 finding blocks launch acceptance.** The implementation makes the long
campaign executable, but its single-attempt protection is scoped to an output
directory rather than the launch approval. This review issues neither a source
acceptance receipt nor a launch acceptance receipt. No new battles were run.
Admission remains two teams; strength remains unmeasured.

Reviewed proposal:
`tmp/selfplay-p3bd-proposal-01/run-manifest.json`, SHA256
`3cc5642435c9e180a016784a8a5bb34444b61a5aeb6bb4747335ce2e2dc66b62`.
Source digest:
`fa4fb84aa11e07abb1e535075e15a3688e914c1ad20af16037200c2e55dd613e`.

## Finding: bind one launch approval to one campaign instance

At `src/doubles/selfplay/long_campaign.py:205–214`, `create()` accepts a fresh
output directory and validates the proposal/source/launch receipts, but neither
the launch receipt nor the resulting job binds that directory or a unique run
identity. `read_job()` also accepts the same job content in another workspace
temporary directory. The capture marker at line 457 and the host/controller
locks protect only each individual job directory.

Consequently, repeating `create` with a new output directory and the same pinned
launch receipt succeeds during the launch window. Both jobs can then pass
`capture`. Each receives the entire reserved 8,192-case schedule and four lanes.
A fresh-directory retry after an uncertain first capture, or two concurrent
invocations, can therefore repeat the campaign and exceed the approval's intended
four-lane scope. This contradicts the package's one-create/capture continuation
and makes the no-retry restriction ineffective across job directories.

Independent reproduction:
`tmp/p3bd-independent-review-01/repro_launch_reuse.py`, with results in
`launch-reuse-MOCK-ONLY/reproduction.json`. It uses the existing synthetic permit
fixture and real authority/create/read-job/capture functions. The proposal
reader, runtime, clock and subprocess are mocked. One pair of receipts produces
two byte-identical job files and two accepted mock host spawns in different
directories. No actual host or battle was launched. The reproduction is an
authority regression, not evidence that duplicate production campaigns occurred.

Bind the separately approved launch to a canonical job path and immutable run
identity, and enforce that binding in both creation and every job read before
capture/host execution. Keep the atomic capture marker at that uniquely approved
location. An atomic shared consumption record keyed by launch approval is an
alternative. A check confined to `create()` is insufficient because a copied
job must also be rejected. Do not automatically renew approval or remove start
markers after an uncertain exit.

Add focused regressions for repeated creation in a different directory, copying
an unstarted job, concurrent capture, and an interrupted first capture. Exactly
one host spawn may be authorized per approval; archival assessment must remain
readable after the launch window expires.

## Independent validation

- **261 tests passed in 84.13 seconds**, using the project Python 3.11 environment.
  This repeats the six-module targeted suite; it does not add a new Rust or
  fresh-native claim.
- The 312-source closure, all 309 preserved parent sources, all 1,024 complete
  eight-game headers and the original 8,192 reserved cases verify.
- The saved inspection reproduces all **128 games / 2,901 boundaries**, including
  12,116 actor sides, 6,058 proof states, 3,456 dependency rejection counts and
  56,261 historical words. The selected samples and both statistical results
  match the original inspection exactly.
- The paired P3BC evidence reconciles **256 saved executions / 5,802 boundaries**.
  Both configurations' raw normalized trajectory hashes match; reducer samples
  and statistical results reproduce. The BC/BD reference scan checked 4,494
  file versions totaling 1,461,981,829 bytes across 60 recursive manifests.
- The source-evidence calculation reproduces the exact three-team corpus,
  engine/native/data bindings, 18 retained types / 143 fields and historical
  rare-Protect evidence. The integer partitions cover all 2^32 words for each
  denominator 81, 243 and 729; their success counts are respectively 53,024,288,
  17,674,763 and 5,891,588.

The release's saved-worker process fixture remains a useful process-plumbing
test. Its authorization reader and worker command are substituted, so its
32 saved games / 467 boundaries are neither fresh-native integration nor new
statistical credit. No new requirement to hunt rare success seeds is introduced.

The source review distinguishes identity checks from the complete current-pool
transfer argument: unchanged Protect code and historical selected witnesses do
not independently prove every reachable future state. The preserved connected
state, retention, flinch, observer and constructor arguments remain part of that
explicit contract review. No conditional-IID theorem or broader-pool admission
is asserted here. Repairing the controller will require a new frozen proposal;
the verified unchanged native and historical evidence can be carried forward by
hash rather than rerunning the closed campaigns.

## Next step

Repair the one-use launch binding, add the focused regressions, and seal a new
proposal preserving the reserved schedule and prior evidence. Then complete the
source/rare-transfer acceptance against that exact version and separately bind
launch approval to the one intended campaign instance, fresh resource evidence
and announced window. Do not launch the current proposal.

Four lanes remain a reasonable provisional choice from the P3BC benchmark. Its
reported 1.558865x host ratio comes from a fixed two-then-four order with different
policy weights from the long schedule; it does not establish a long-run ETA.
The 4.38 / 11.26 / 22.52 hour planning scenarios remain assumptions, not measured
campaign durations. Complete final-verdict review still precedes any third-team
admission or learner scaling.

Review scripts, targeted-test JUnit, reproductions and the final audit record are
under `tmp/p3bd-independent-review-01/`. An initially suspected obligation-order
issue was disproved: authority reads the main manifest, whose order matches the
review request. The sorted capsule is not the authority's order source. The
negative check is preserved; there is only one actionable finding.
The first audit harness attempt also stopped on integer dictionary keys versus
JSON string keys; the corrected harness normalizes IDs and reducer ordering to
the frozen benchmark's published summary. Both attempts are preserved. Neither
review-harness correction changed production sources or campaign evidence.
