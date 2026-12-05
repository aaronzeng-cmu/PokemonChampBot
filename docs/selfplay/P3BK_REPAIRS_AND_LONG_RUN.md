# P3BK: update-audit and parity repairs; authorized long experiment

Repair validation completed 2026-10-26T00:58:52.013830-04:00. The two P3BJ findings are fixed together. The user's conditional launch grant is recorded separately from self-validation; no new independent acceptance is claimed. The original changes-required review and all old evidence remain intact.

## Repairs and validation

The production training auditor retains a distinct pre-update learner model and reuses the accepted P3BI learning_check on learner-only samples. It verifies changed learner parameters, phase/player/sample counts, advantage mean/std, initial entropy/value error, behavior reproduction errors, final approximate KL/value MSE and the KL stopping rule. Intermediate epoch records must be finite and consistent with stopping; this is not full replay of every intermediate gradient. One actual rollout per arm/seed still requires exact optimizer recovery.

Positive controls use a real masked synthetic PPO update, real stored trajectories and real population checkpoints through the production worker-to-auditor path. Individual corruptions reject, including unchanged weights with nonempty AdamW state, fabricated advantage statistics, entropy/value summaries, final KL/value errors, phase/player counts and stop flags. The two original saved-P3BI review reproductions now reject as required.

Parity is exactly36 contexts per arm/seed: nine ordered team pairs × CTS/OTS × learner sides0/1. The diagnostic uses the same explicit stratified constructor. Contexts stay paired across backends and disjoint from training/development/holdout domains.

All200 targeted checks pass:186 main/repair regressions,12 authority controls and the two original review reproductions. The fresh340-execution diagnostic and passive audit pass 4633 boundaries / 8197 decisions, including72 parity executions and fresh-process12-prefix-boundary recovery. This is a bounded integration diagnostic, not another mechanics campaign. The accepted P3BI result and its independent re-audit were reused. No battle PPO updates or new team admissions occurred in the repair package.

## Frozen long-run scope and authority

Proposal: tmp/selfplay-p3bk-experiment-proposal-02/run-manifest.json
SHA256: ba7990c29d53f4e8ca2056020efe975f995eea08b93dde9e97e6f4eb04b6199f
Source digest: 1cd0ad4cd05a92197fe8f193999184ebcda34ba97187a449096aeafcca87f160
Bound sources: 342; all327 accepted execution sources and three P3BI auditor files remain unchanged.

Budget is24,576 primary training games,12,096 evaluation games,384 recovery replays and432 learned native/reference parity executions:37,488 total,384 more than P3BJ. Six runs: three seeds × latest/population arms,4,096 games each;64-game rollouts; maximum768 primary optimizer steps. No other sampling/learning/acceptance budget was expanded.

The direct authorization was: “After fixing those issues, you can launch the long run”. The sealed authority binds this exact revised proposal and completed repair evidence; it is explicitly self-validation plus human approval, not a fabricated independent review. The original independent review remains changes-required as historical evidence.

Repair evidence: tmp/selfplay-p3bk-repair-validation-01/run-manifest.json
Human grant: tmp/selfplay-p3bk-human-launch-approval-01/run-manifest.json
Launch authority: tmp/selfplay-p3bk-launch-acceptance-01/run-manifest.json

The production authority reader succeeds; canonical output and claim remain absent at this repair seal. Before launch, refresh resources/processes, announce the concrete7–11-hour estimated window and start the one canonical attempt. Retain the12-hour monitored host wall, outer allowance and declared CPU/RSS/CUDA/storage caps. Complete all training, recovery, development/final evaluation and artifact audit without additional successful-phase approval stops. No extension, retry, censor substitution or unfavorable-result pooling.

Admission stays at three native teams. The32-family reference cohort remains unadmitted; the native certificate does not cover it. Competitive strength remains unmeasured. No paid compute, ladder, live deployment, emulator input or messages to others are authorized.

## Continuation

Launch/status and final completion records will be appended below. Stop/report genuine failures or missing durable exits without silently restarting. Preserve every source capsule, approval, claim and failed artifact.

## Long experiment launched — 2026-10-26T01:03:02.4640369-04:00

The single hidden launch capture is PID 46632; the canonical worker is PID 22332 (birth in its child record). Run ID is c00dca47195b425c997c8812be1665d9. The global claim is consumed; never create another host or retry this attempt in a fresh directory.

Fresh preflight passed at01:02 EDT: about8.3 GiB available RAM,10.8 GiB GPU free,150.9 GB disk free,AC power,low CPU load,no other matching experiment process,and342 frozen source/environment bindings verified. The announced estimate is7–11 hours: expected completion 2026-10-26T08:03:02.391117-04:00 to 2026-10-26T12:03:02.391117-04:00. The12-hour host cap and outer capture allowances remain active.

Startup observation at 2026-10-26T01:06:58.784990-04:00: 192 complete primary training games are reported; the run is incomplete. Resource/exit records and the final audit are authoritative. The first64 games completed two optimizer steps; no error was recorded in the captured logs at this check.

Quiet monitor: review-long-learning-experiment,every30 minutes. It reports failure/intervention or the complete audited result,not routine healthy progress. Read-only helper: tmp/p3bk-progress.py. Bound completion helper: tmp/p3bk-finalize-long-run.py,run once only after durable normal completion; never restart a missing-exit or failed job.

Primary records: tmp/selfplay-p3bk-start-01/long-cli/command.json (external actual CLI exit),canonical .outer/command.json (actual host exit),canonical .host/command.json (actual worker exit),all six recovery command exits,and the sealed result/audit/host/outer releases. All six cases,development/final evaluation,432 parity executions and384 update audits must complete before any result promotion.

Admission remains three;competitive strength is unmeasured. The32-family reference cohort is still unadmitted.

## P3BK long experiment FAILED: RSS guard — 2026-10-26T04:08:19.228833-04:00

The single run c00dca47195b425c997c8812be1665d9 stopped at approximately03:44 EDT October26 after
9653 seconds (2h41m). The frozen8GiB process-tree RSS limit was exceeded:
8,598,814,720 bytes observed versus8,589,934,592 allowed. Worker exit15;
outer and external CLI exits1. This is a durable resource failure,not an
uncertain missing exit. The host cleaned up owned PIDs11104/22332;its
post-cleanup survivor record is empty. Both power holds released.

Saved progress reports12,288 primary games/384 optimizer steps and two
completed case records. The third case reached4096 primary games but did
not complete its case. These are unaudited partial prefixes: no result,
automatic audit,host,outer or final success release exists. No learning
verdict or strength claim is issued. Original evidence,claim,approval,
sources and passive helpers remain preserved;no retry/resume/replacement
or finalization helper was launched. Proposal/authority and passive-helper
hashes verified;full battle/update auditing was not run.

Failure receipt:tmp/selfplay-p3bk-failure-release-01/run-manifest.json.
Report:docs/selfplay/P3BK_REPAIRS_AND_LONG_RUN.md.
Monitor review-long-learning-experiment is PAUSED after this terminal
milestone. Next:investigate/bound host memory growth using saved evidence;
validate a repair before any separately authorized fresh experiment.
Native admission3;reference32-family cohort unadmitted;competitive strength
unmeasured. Prior records below remain historical.


## P3BL follow-up — 2026-10-26T10:48:03.817070-04:00

The memory-retention repair and complete bounded validation are recorded in [P3BL_MEMORY_REPAIR.md](P3BL_MEMORY_REPAIR.md). The P3BK failure, claim and original verdict remain unchanged; no fresh learning run has launched.

## P3BL follow-up — 2026-10-26T10:49:38.023470-04:00

The memory-retention repair and complete bounded validation are recorded in [P3BL_MEMORY_REPAIR.md](P3BL_MEMORY_REPAIR.md). The P3BK failure, claim and original verdict remain unchanged; no fresh learning run has launched.
