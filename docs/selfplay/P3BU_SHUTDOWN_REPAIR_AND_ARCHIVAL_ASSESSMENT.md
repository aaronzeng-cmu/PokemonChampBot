# P3BU shutdown repair and separate P3BT archival assessment

The original P3BT campaign remains failed. Its claim, final-family exposures, shutdown receipts, frozen405-source proposal and failed release are immutable. This package does not invoke the original finalizer or authorize another campaign.

## Versioned host repair

New files `windows_job_v2.py`, `process_ownership_v2.py`, `owned_host_v2.py` and `owned_child_bootstrap_v2.py` provide a separate host basis. The original `diverse_host.py` and every other P3BT frozen source remain unchanged. Existing campaign entry points are not silently migrated to this basis.

The bootstrap waits for a parent handshake before launching work. The parent first assigns a non-breakaway Windows Job Object with kill-on-close containment. This closes the initial workload-spawn race. Nested jobs preserve ownership through the cold worker. Kernel job membership supplements an explicit birth registry; every previously owned birth continues to receive status/CPU/RSS inspection after reparenting. Kernel job CPU also includes terminated members. Sampled RSS and kernel peak commit are recorded separately and are not interchangeable limits. Windows behavior follows the [Job Objects documentation](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects) and [basic accounting structure](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_basic_accounting_information).

Missing PID/birth replacement is distinguished from unknown inspection. Required status/counter errors fail completion; metadata-access errors are recorded separately. The record retains executable/name/command, parent PID/birth where available, first/last observation and explicit exit evidence. Forced termination is a separate failure even after confirmed cleanup. Cleanup targets the private job or the held blocked-bootstrap process handle, not a current process selected by a historical PID.

The host checks kernel-job quiescence and records termination requested versus confirmed. A clean worker0 is insufficient if any owned process survives, any required inspection is unknown, forced cleanup occurs, resources fail, or power release fails. Assignment failure keeps the bootstrap blocked and terminates it without launching the workload.

## Completed bounded validation

22 targeted tests passed. They include real Windows ordinary children, cooperative/delayed helpers, deliberate orphan retention and confirmed termination, growing orphan RSS enforcement, worker failure, capture exclusivity, injected inspection failure and failed job assignment before handshake. Pure controls cover PID/birth replacement and prevention of retrospective archival success. Captures: `tmp/selfplay-p3bu-preparation-01/tests-01`, `tests-02` and final `tests-03`. Earlier test captures are preserved.

The separate CUDA/checkpoint/recovery lifecycle passed in153.391seconds under the repaired host. It ran128 diagnostic games and an exact64-game cold replay, with4 producer PPO steps and2 replayed steps, zero primary campaign credit and no confirmation-family evaluation. The reference pool closed explicitly. Both enclosing and recovery commands have actual normal integer0 exits, released power, no forced cleanup, no unknown required inspection and confirmed empty jobs. The enclosing job counted13 processes;9 were observed with full PID/birth metadata, including Python, Node and console helpers. Short-lived members are included in kernel CPU accounting even when their process metadata is not sampled. This validates the exercised lifecycle and new ownership checks; it does not identify or prove repair of P3BT's unresolved historical leak.

Lifecycle capture/result: `tmp/selfplay-p3bu-lifecycle-01` and `tmp/selfplay-p3bu-lifecycle-01-result`.

## Separate archival policy

Frozen policy: `config/selfplay/p3bu_archival_policy.json`, SHA256 `37b12230665fc979d6f9905663af00b9a3f1754eab227ae110964eacea0480e4`. Source/policy basis: `tmp/selfplay-p3bu-assessment-policy-01/run-manifest.json`, SHA256 `6a0a875c8ad5e82bf82d44c6aec8a3582a257300cf7f959f9290e2f5c667dd0a`.

The passive assessment checks every scheduled stored game and the384 precomputed teacher-state games, reconstructs the19,968 evaluation rewards, reproduces all frozen statistics and descriptive family outcomes, reconciles original/cached controls and correction histories, and revalidates all288 saved tensor/optimizer/RNG/clock chains, three recorded teacher-replay lineages and six saved recoveries. It does not run policy forwards, teacher fits, optimizer updates, simulator resets, an old finalizer or a new campaign. Recorded objective audits are lineage evidence; this assessment does not replay their intermediate gradients or independently re-execute their model forwards.

Operational status remains failed and `clean_shutdown_pass=false`. Historical orphan CPU/RAM coverage cannot be reconstructed from the old sampled resource file. The policy therefore retains `scientific_status=provisional-resource-assurance-unresolved` even if all passive checks pass. New clean lifecycle results cannot retroactively establish old cap compliance. This is a separate archival assessment rather than a successful campaign or competence admission.

The passive assessment completed normally under its frozen v2 repair basis in `tmp/selfplay-p3bu-archival-01`, with result `tmp/selfplay-p3bu-archival-01-result`. Its source policy and the later hardened v3 candidate remain separate, explicitly versioned inputs to the one consolidated review.

## Historical identity lookup

A new narrowly scoped outside-sandbox lookup executed for historical PID35004's creation window05:34:20–05:34:26UTC. Security4688 returned no matching events; the Sysmon Operational log is not present. Capture: `tmp/selfplay-p3bu-preparation-01/event-lookup-01/result.json`. These results do not identify the historical process or explain its leak. No current process was selected using the old PID.

Native admission remains3/reference exact32. Competitive strength and author-performance replication remain unmeasured. No future training, scaling, policy promotion or deployment is authorized by this package.

## Suspended-start hardening and latest validation

Internal inspection identified a remaining pre-assignment interpreter-launcher race in the first repair basis. The hardened version is `owned_host_v3.py` with `windows_job_v3.py`: it creates the bootstrap using Windows CREATE_SUSPENDED, assigns the job, verifies/reopens the sole initial thread and resumes it, then releases the existing workload handshake. Even interpreter-startup helpers must therefore inherit the private job. The earlier v2 sources remain fixed for the active passive archival assessment; that separate policy is not rewritten. Production entry points remain unchanged pending any future new proposal.

The latest consolidated suite passed27tests, including deliberately delayed job assignment with an assertion that no interpreter child can start before assignment. Additional real post-parent-exit CPU/RSS controls and short-lived CPU accounting passed. The hardened CUDA/checkpoint/recovery lifecycle passed normally in150.406seconds with128diagnostic games plus64cold replay games,4producer+2replayed PPOsteps,zero primary credit,empty jobs,no forced cleanup or required inspection error and released power. Capture/result:tmp/selfplay-p3bu-lifecycle-02 and -02-result. Both bounded lifecycle revisions together executed384diagnostic/replay games,8producer PPOsteps and4cold-replayed steps;these do not extend P3BT or add statistical samples.

Windows API references:[process creation flags](https://learn.microsoft.com/en-us/windows/win32/procthread/process-creation-flags),[ResumeThread](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-resumethread). The hardened source basis and completed passive assessment are both inputs to the separate consolidated technical review. That review does not grant historical operational success or new launch authority.

## Authorized review correction: terminal storage accounting

The single reviewer-agent pass found a furtherP2 gap in v3's inherited15-second storage cache:a short workload could cross its output cap just before exit and receive normal_completion=true. The original reproduction is preserved in tmp/p3bu-bugbot-review-01/storage-repro-result.json. The human explicitly authorized “Fix it and verify in this package (Recommended)” while this same review remained open.

Current v3 now refreshes storage during terminal/quiescent checks,charges the final resource/power receipts and includes the exact prospective command bytes before recording success. Command-byte accounting also matches the storage reader when scopes overlap. An empty job is recorded truthfully even if storage already failed. No cleanup is fabricated solely to report an over-cap empty job. The final suite passed30tests in18.25seconds. The reviewer's original2048-byte/1024-cap simulation now returns normal_completion=false/resource_violation=storage;real short-workload,large-receipt and overlapping-scope regressions also pass.

The tests-06 and tests-07 failed captures are preserved. The first caught a missing empty-job confirmation on the new cap-break path;the second exposed a timing-dependent test assumption about resource-log size. The implementation flag was corrected and the receipt test now uses explicit deterministic padding to model a large durable log. Final capture:tmp/selfplay-p3bu-preparation-01/tests-08.

The CUDA/checkpoint/recovery lifecycle-02 binds the pre-storage-correction v3 basis in source package-01. The storage-only delta is covered by the new real and process-free cap checks;no additional battles/recovery were run for it. The separately frozen v2 archival assessor continues on its original policy basis;it is not rewritten or silently repeated. Its final output size will be independently checked after completion. The current corrected source package is tmp/selfplay-p3bu-review-package-02/run-manifest.json;package-01 remains historical evidence.

## Completed passive archival checks

The one separate assessor exited normally with released power,an empty job,no forced cleanup,no required inspection error and no resource violation. It checked all42,026sealed result files,all40,512root games and384teacher preparation games,reconstructedall19,968evaluation rewards,reproduced every frozen statistic and descriptive family outcome,verified all288saved tensor/optimizer/RNG/clock boundaries and recorded objective-audit lineages,three teacher-replay lineages and six recoveries. It also reconciled the six original/cached full32-family control sets. It ran zero new games,model forwards,optimizer steps,teacher fits or original finalizers. Recorded objective/teacher audit lineage is distinguished from a newly executed objective/gradient/teacher replay.

The arithmetic primary result is inconclusive:candidate original-heuristic score48.57%,clustered95%interval[36.79,61.21]%. The frozen rule requires lower95strictly greater than50%. This reproduces saved evidence;scientific acceptance remains provisional because historical orphan resource assurance is unestablished. P3BT remains operationally FAILED. Neither worker0 nor the archival assessor's clean exit changes that verdict.

Declared secondary paired final contrasts(all percentage points;three ancestries/crossed families):

- candidate versus warm-only, predecessor: 5.99pp,95%[-2.26,15.71].
- candidate versus warm-only, ensemble: 5.21pp,95%[-3.27,14.58].
- candidate versus warm-only, heuristic: 2.86pp,95%[-6.97,12.50].
- candidate versus warm-only, variant: 1.95pp,95%[-6.22,9.43].
- candidate versus parent, predecessor: 3.91pp,95%[-5.29,13.66].
- candidate versus parent, ensemble: 4.95pp,95%[-4.68,14.10].
- candidate versus parent, heuristic: 3.26pp,95%[-6.53,12.44].
- candidate versus parent, variant: 3.52pp,95%[-5.93,12.24].
- candidate versus continuation, predecessor: 4.43pp,95%[-5.00,15.00].
- candidate versus continuation, ensemble: 4.56pp,95%[-6.06,14.88].
- candidate versus continuation, heuristic: 3.39pp,95%[-7.67,13.52].
- candidate versus continuation, variant: 0.78pp,95%[-10.36,11.73].
- warm-only versus parent, predecessor: -2.08pp,95%[-10.67,5.60].
- warm-only versus parent, ensemble: -0.26pp,95%[-8.62,7.31].
- warm-only versus parent, heuristic: 0.39pp,95%[-8.93,10.00].
- warm-only versus parent, variant: 1.56pp,95%[-7.25,9.91].
- continuation versus parent, predecessor: -0.52pp,95%[-9.68,7.80].
- continuation versus parent, ensemble: 0.39pp,95%[-9.04,9.26].
- continuation versus parent, heuristic: -0.13pp,95%[-9.14,8.74].
- continuation versus parent, variant: 2.73pp,95%[-5.60,12.19].

These20contrasts are secondary,with the frozen multiplicity limits. Candidate-versus-warm-only addresses continuation after the same teacher fit;candidate-versus-parent remains the combined supervision/opponent/PPO intervention. No favorable seed,context,opponent or endpoint was selected.

Final per-seed/opponent scores(percent),in the declared seed order2026110101/0102/0103:

- parent, predecessor: 51.17/48.05/54.30.
- parent, ensemble: 51.17/48.44/51.56.
- parent, heuristic: 47.66/45.31/42.97.
- parent, variant: 37.89/38.67/42.19.
- warm-only, predecessor: 44.53/46.09/56.64.
- warm-only, ensemble: 48.83/46.48/55.08.
- warm-only, heuristic: 44.92/48.83/43.36.
- warm-only, variant: 41.02/40.62/41.80.
- continuation, predecessor: 49.22/50.78/51.95.
- continuation, ensemble: 50.78/51.95/49.61.
- continuation, heuristic: 43.75/47.66/44.14.
- continuation, variant: 37.11/46.88/42.97.
- candidate, predecessor: 53.52/52.73/58.98.
- candidate, ensemble: 56.25/51.95/57.81.
- candidate, heuristic: 52.34/46.09/47.27.
- candidate, variant: 43.75/40.23/45.31.

Per-family own/opposing outcomes remain descriptive in the sealed family-outcomes.json;they add no inferential tests or independent samples. Three ancestry clusters and16fresh final families limit generalization. All previously final families remain exposed for future planning. Competitive strength and author-performance replication remain unmeasured.

Correction accounting:stored corrected-game instances bycategory {};correction events {}. The frozen historical replay law reconciles0additional reference-verification executions/0boundaries,without extra sample credit. This is a source/receipt reconciliation,not a new replay by the archival assessor. All384teacher preparation games were read;0contained natural corrections. Nominal40,512post-launch and40,896including preparation must remain distinguished from physical verification operations.

No fresh long training is authorized. First retain the provisional archival status and review the consolidated repair. A future campaign would require a new canonical identity,new exposure exclusions,measured budget and separate direct-human grant.
