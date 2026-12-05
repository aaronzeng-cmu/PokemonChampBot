## Current status: COMPLETE AND AUDITED — 2026-10-28T05:30:32.244392-04:00

The single campaign closed normally. All28,560 executions,192 update audits and384 primary optimizer steps passed integrity and final verification. Captured execution-plus-automatic-audit wall was5h05m;passive final verification took124.3s separately. The completion follow-up has been deleted;no new run or scaling is authorized.

Held-out score versus each continuation's frozen predecessor is58.14percent (95percent interval50.92–64.97),with per-seed scores58.59,56.45,59.38percent. Gain over0.5 is+8.14percentage points (95percent interval+0.92–+14.97). The prespecified useful-gain verdict remains **inconclusive** because its lower bound does not exceed+5points. This is not a failed execution or a passed useful-learning gate.

Against the fixed heuristic on the same final families,the final policies score10.09percent versus9.18percent for predecessors;paired change+0.91points (95percent interval−3.90–+6.25). Against the frozen ensemble,final score57.10percent versus48.31percent;paired change+8.79points (interval−1.00–+18.29). Restricted improvement against prior neural policies therefore does not establish competent heuristic-opponent play. Three training seed clusters and16 final families limit inference. Competitive strength and author-performance replication remain unmeasured.

Final release:`tmp/selfplay-p3bo-long-final-release-01/run-manifest.json`,SHA256`4a7b6d21a6eca7fe8d8ded88fd4939d58d8ab4665a79c011fc01fb9e9e851348`. Outcome/performance receipt:`tmp/selfplay-p3bo-outcome-release-01/run-manifest.json`. Native admission3;reference admission remains the exact32 reviewed training teams. Closed evidence,failed probes/review harnesses,approvals and one-use claims remain preserved.

Historical preparation,running and completion records follow unchanged.

## Current status: RUNNING — October 27, 11:49 PM EDT

The single approved 28,560-execution,32-family reference campaign is running. Independent integration accepted;fresh resources/processes and reviewed helpers verified. Expected completion:October28,05:30–07:05EDT,provisional. Quiet30-minute follow-up is active;notify only failure,intervention or audited completion. No restart,replacement,extension or scaling. Native admission3;reference exact32 teams;competitive strength unmeasured. Historical preparation/review records follow unchanged.

# P3BO cleanup verification and diverse campaign continuation

The user authorized the proposed 28,560-execution campaign on 2026-10-27,
subject to checking the recent cleanup first. No cleanup regeneration was
necessary. The campaign has not launched. Independent reference integration
and admission review is still required; the user has been asked whether a
separate reviewer agent may complete that gate. This document does not issue
admission, compute authority or independent acceptance.

## Cleanup and prelaunch repair

`tmp/selfplay-p3bo-cleanup-audit-01/run-manifest.json` verifies the old proposal,
359 source files, full engine inventory, build and Dex, all three corpus splits
and their provenance/seals, all 2,836 diagnostic artifacts, the separate audit,
completion records, runtime fingerprint and all six P3BM final checkpoints.
Model and complete optimizer/RNG state hashes load correctly. The canonical
future output and claim were absent; no relevant learning process was found.
This establishes that the cleanup removed no critical campaign dependency.

A harmless sleeper probe then reproduced a controller resource-observation
race: an atomically renamed progress file can disappear between `is_file()` and
`stat()`, raising `FileNotFoundError` and aborting the host. The original failed
probe and actual exit/cleanup records remain at
`tmp/selfplay-p3bo-host-probe-01/`. It ran no battles or learner updates.

The repair uses one stat per enumerated path and tolerates only disappearance
during live resource accounting. Permission errors still fail. Sealed artifact
membership and hash verification remain strict. Four new regression tests and
88 existing diverse-learning tests pass: **92 tests in 30.71 seconds**. The real
controller also passes a second disappearing-file probe with integer-zero exit,
released power hold and no cleanup or survivors; its sealed evidence is
`tmp/selfplay-p3bo-host-postrepair-probe-01/run-manifest.json`.

## Exact replacement candidate

Proposal: `tmp/selfplay-p3bo-proposal-01/run-manifest.json`.
SHA256: `40a94236764fc8de823a0ec2bc22813e11f66c6069edb774e762b2493cf35985`.
Run ID: `4b96c724a68646b6ae18a7c91829510e`.
Canonical output: `tmp/selfplay-diverse-runs/4b96c724a68646b6ae18a7c91829510e`.

All 345 previously accepted P3BM sources remain unchanged. Of the 359 P3BN
sources, 358 remain unchanged; only `diverse_host.py` changes, and the storage
regression file is added, giving 360 current bindings. Teams, family assignments,
spreads, seeds, schedules, calibration, model ancestry, design and budget are
identical. The old proposal and its historical evidence remain preserved;
their diagnostic results are not relabeled as validation of the repair.
`tmp/selfplay-p3bo-repair-evidence-01/run-manifest.json` records the comparison.

Fresh current-source production diagnostic:
`tmp/selfplay-p3bo-diagnostic-01/`, captured under
`tmp/selfplay-p3bo-start-01/repaired-diagnostic/` with a 1,920-second external
limit. The required full diagnostic has 2,608 complete executions, six
disposable update boundaries, three fresh-process recoveries and zero primary
training credit. A separate passive audit must pass before technical acceptance.
No diagnostic prefix may be promoted, pooled or retried silently.

## Approved workload and interpretation

The unchanged proposal contains 12,288 primary games, 14,976 evaluation games,
336 calibration games, 192 recovery replays and 768 learned reference adapter
controls: **28,560 total executions**, 192 primary update boundaries and at most
384 primary optimizer steps plus six recovery steps. Three continuations inherit
the exact P3BM latest-arm models, AdamW and RNG state. This is incremental
learning with project defaults, not from-scratch training or author performance
replication.

The reference-only candidate covers 32 training, eight development and sixteen
final families, all disjoint and sealed. Native admission remains three teams;
the 32 reference training teams require exact independent integration acceptance.
No native mechanics widening follows this campaign. Opponents and primary
held-out endpoint remain frozen; negative and inconclusive outcomes are valid.
Competitive strength remains unmeasured.

Resource caps remain 12 hours host time, 86,400 observed CPU seconds, 8 GiB
process-tree RSS, 4 GiB aggregate PyTorch reservation and 24 GiB artifacts. The
5.7–7.3-hour execution estimate is provisional and must be refreshed after the
repaired diagnostic. Before launch, refresh resources/processes and announce
the actual start/finish window. No paid compute, ladder, live deployment,
emulator input or messages to others are authorized by this campaign.

## Completion and continuation

Prepared exclusive launcher: `tmp/p3bo-launch-capture.py`; read-only progress:
`tmp/p3bo-progress.py`; passive finalizer: `tmp/p3bo-finalize-long-run.py`.
They are prepared scripts, not evidence that launch occurred. Before launch,
bind their exact bytes, the independent integration receipt, the separate human
grant and exact proposal in one launch bundle. Never modify frozen sources or
bound helpers while the campaign runs. Never restart after a consumed claim,
missing durable exit, failure or existing attempt directory.

The host automatically completes all seeds, recovery, evaluation and artifact
audit. Finalization requires integer-zero external, outer, worker and all three
recovery exits; released power holds; no cleanup, survivors or resource violation;
complete sealed releases; all exact execution/update floors; source/build/pool,
approval and claim lineage; and independently reproduced statistics. CLI zero
alone is insufficient. Run the passive finalizer once only after normal durable
completion and preserve every failed artifact. Review the outcome before any
extension, scaling or broader strength claim.

Eleven isolated completion-gate controls pass at
`tmp/selfplay-p3bo-passive-gate-controls-01/run-manifest.json`. They execute only
the finalizer's completion predicate, rejecting missing/boolean/nonzero exits,
incomplete capture, timeout, resource error, observer error, cleanup, survivors
and failed power release. They run no battles and do not execute the finalizer
body or issue any authority.

The missing review is a concrete existing gate in
`src/doubles/selfplay/diverse_scope.py::validate_review`, not a new compute
confirmation. It requires a separate `independent-diverse-reference-integration-v1`
receipt over the exact candidate, family pools, complete diagnostic and passive
audit. The P3BM outcome acceptance covers the old three-team learner and cannot
authorize these reference training families. The user's new campaign launch
grant is already sufficient once that technical review passes; another routine
compute question is unnecessary.

## Repaired preparation validated — 2026-10-27T23:36:28.437887-04:00

Fresh diagnostic and separate passive audit pass all2608 executions/31043 boundaries/54416 actor decisions. All semantic trajectory hashes match the preserved P3BN diagnostic exactly. Six disposable update boundaries,three exact recoveries;12 main and6 replayed optimizer steps;zero primary credit. Peak sampled tree RSS:4.827GiB;conservative main/child reserved GPU:1.273GiB.

Continuous diagnostic start through separate audit exit:27.92min;active captured commands:27.88min;inter-phase/capture overhead:2.22s. Preparation finalization is captured separately.

Refreshed estimate:5.7–7.3h provisional,unchanged12h host cap. Your fresh compute grant is recorded;independent reference integration/admission review remains the launch gate. No long campaign,claim or reference admission was issued.

## Accepted campaign launched — 2026-10-27T23:49:10.784951-04:00

Cleanup dependencies are intact;no critical regeneration was needed. The separate authorized reviewer accepted360 sources,the exact56-family split,all2608 saved diagnostic games/31043 boundaries,179 independent tests and three saved updates. The full production audit covers all six diagnostic updates and three recoveries. Reviewed helper hashes match the pinned bundle. Both helper preservation and runtime-bootstrap repairs were reviewed;11 fresh completion controls and two bootstrap controls passed. No new mechanics campaign was needed.

Single hidden launcher PID40104;worker PID46688. RunID4b96c724a68646b6ae18a7c91829510e;global claim consumed. Exact proposal SHA40a94236764fc8de823a0ec2bc22813e11f66c6069edb774e762b2493cf35985;integration acceptance SHA7051ff93f04ef69a1ce0641647ec1ff1e898ec447315bd8bd2487364fb0baa7e;human launch approval SHA9c6a55bfc1a441859647d5a6991df2c24823a39aa4663ed5846a0b229b9c1de5. The integration is an independent reviewer-agent technical acceptance,not external human review;the separate user grant authorizes compute.

Forecast:2026-10-28T05:29:43.711440-04:00 to2026-10-28T07:05:04.930857-04:00,provisional5.7–7.3h. Budget28560 executions:12288 primary+14976 evaluation+336 calibration+192 recovery+768 learned reference controls;192 primary update boundaries and at most384 primary optimizer steps. Caps12h host/86400 observed CPU seconds/8GiB tree RSS/4GiB aggregate PyTorch reservation/24GiB artifacts. Native admission3;reference training admission only these32 exact teams;no native widening. Strength remains unmeasured.

Read-only progress:tmp/p3bo-progress.py. The host automatically completes all seeds,recovery,evaluation and full artifact audit. Never restart,retry,replace,pool,extend or exclude samples;preserve any failure/uncertain exit. After durable normal external,outer,worker and three recovery exits,power release and complete sealed releases,run the bound passive finalizer once using project Python:

`C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe tmp/p3bo-run-guarded.py finalization-audit 900 C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u tmp/p3bo-finalize-long-run.py`

Both start/finalization-audit and tmp/selfplay-p3bo-long-final-release-01 must be absent beforehand. Never repeat an attempt with missing exit or existing output. Inspect actual command exit and sealed final manifest,not CLI zero alone. Finalization verifies full artifact membership/hashes,all exact floors,192 update audits and independently recomputed final statistics,then records the result. No extension/scaling or competitive-strength claim follows automatically.

## Complete audited campaign — 2026-10-28T05:25:04.497273-04:00

All 28560 backend executions reconcile:12288 primary,14976 evaluation,336 calibration,192 recovery replays and768 learned reference controls. All192 update audits pass;384 primary optimizer steps. Captured CLI wall:5.076h. Integer-zero external/outer/worker/recovery exits, released power holds, exact source/build/approval/claim lineage and full artifact membership/hashes verified.

Primary held-out gain:0.0814;95% interval[0.0092,0.1497];verdict:inconclusive. Per-seed gains:{'2026102801': 0.0859375, '2026102802': 0.064453125, '2026102803': 0.09375}.

Three continuation seed clusters,16 final families and the frozen opponent suite limit interpretation. Negative/inconclusive results remain valid. Native admission remains3;reference admission is restricted to the exact32 reviewed training families. Competitive strength remains unmeasured;no automatic extension or scaling.

## Measured cost and continuation

Captured CLI wall:18272.361s;internal execution:13126.648s;final verification:124.315s. Gross completed backend execution rate:1.563/s,including recovery and adapter controls. This is not raw simulator throughput or a matched native speed comparison. There were134003 primary learner decisions.

Primary component seconds:collection2715.08;serialization1378.60;packing/behavior audit2203.94;optimizer577.12;boundary audit127.00. Evaluation components:collection2718.97;serialization1298.52;behavior audit1229.03;total5283.89. Captured wall minus internal execution is5145.71s and includes the automatic full audit,source checks,startup and wrappers;it is not an isolated pure-audit measurement. Optimizer work was only3.16percent of captured wall. Collection,packing,serialization and audit remain larger measured cost centers than gradients.

Peak sampled external process-tree RSS:6.275GiB (8GiB cap);peak observed artifacts:7.095GiB (24GiB cap);conservative parent-plus-largest-recovery PyTorch reservation:2.518GiB (4GiB cap). These are sampled observations/conservative recorded allocator peaks,not proofs of every instantaneous OS allocation.

Next major decision:review the weak fixed-heuristic performance and the inconclusive useful-gain result before extension or scaling. Inspect tactical errors and evaluate whether stronger-opponent training or explicit static mechanics features address them. Do not assume a larger continuation of the current self-play recipe will close that gap. No additional compute,team admission,model migration,ladder or deployment follows automatically.
