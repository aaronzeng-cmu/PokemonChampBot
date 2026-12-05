# P3BG independent three-team runtime integration review — 2026-10-25T04:37:14.685258-04:00

**Accepted. No blocking findings.** This exact capability, adapter, collector
validation and admission API are ready for a separate explicit three-team
admission action. This review does not issue that admission. Existing operator
admission remains two teams; learner scaling is not authorized and strength is
unmeasured.

## Accepted scope

Capability: `tmp/selfplay-p3bg-capability-04/run-manifest.json`, SHA256
`9b4b4343a40e95f827e50c65c3e326c6eb13247b016ddefc74beb3631f1ff8bd`.
Source digest: `81476db25a5a3f84e4ad3315a7cfed00f24628424d4c99385f20b3bfcb90ae46`; 320 source files.
Submitted validation: `tmp/selfplay-p3bg-validation-01/run-manifest.json`, SHA256
`3a4be84e83bda672f2fbf44f533f029c1b0733a2b06facdb8f286aceb859f218`.
Independent acceptance: `tmp/p3bg-independent-review-01/acceptance/run-manifest.json`.
Sealed review: `tmp/p3bg-independent-review-01/review/run-manifest.json`.

The exact three semantic/runtime team bindings, opponent pool, CTS/OTS modes,
continuous Gen5 chance mode and seven declared operations are accepted. This
does not cover other teams, altered sets, another regulation or broader learner
behavior. The P3BF accepted verdict and archival release remain the native
mechanics/source basis; their hashes, linked review evidence, native build,
engine inventory/content and current source closure verify. The prior complete
8,192-game archival audit is consumed as accepted evidence, not repeated here.

## Review findings and independent checks

The eight additions form a separate versioned API over 312 unchanged frozen
files. The adapter inherits the existing transactional reset/step, action
mapping, immutable actor projection, terminal rewards, cutoff and owned-restore
behavior. Its constructor selects the accepted three-team native backend and
requires the new capability/admission types. It introduces no reference fallback
or new native mechanics. Corpus/runtime identity includes roster/move order,
spreads, nature and IVs; reset accepts only exact certified team IDs.

The capability verifies the independently accepted P3BF lineage without trying
to restore the old campaign environment. Runtime execution still verifies the
current executable and injection-switch binding. Certificate/source/build/corpus
drift, old two-team approval, and an unaccepted review cannot become three-team
training admission. The explicit admission reader binds ordered team IDs,
opponent pool, modes, operations, chance mode, complete bounded validation and
the independently supplied review hash. Its positive path is a trusted operator
review input, not a cryptographic signature or autonomous review generator.

- **162 targeted tests independently passed in 65.27 seconds**. This includes
  unchanged two-team runtime and diversity tests, all nine three-team pairings
  in both modes, immutable observations, rejected/atomic resets and steps,
  stale/foreign choice rejection, projection-error rollback, clones/restores,
  cutoff handling, drift rejection and the standalone validator's closing guard.
  Synthetic admission fixtures are unit inputs, not operator admissions.
- **18 paired games / 310 boundaries / 656 actor sides / 52 owned restores**
  reproduced the submitted differential object exactly, including all per-game
  traces, candidate indices, actor hashes and terminal rewards. Both native and
  reference engines executed; all nine ordered pairings in CTS/OTS were covered.
- **72 collector plays** in native/reference/reference/native order reproduced
  all per-game hashes and aggregate trajectory digest
  `7257fcccfef0e6ad57a74fab3e79d62ff051c863534720a299f3113964e8cfb7`. Only orchestration episode IDs are normalized.
  Those trials contain 1,036 boundaries, 1,812 actor decisions and 160 owned
  snapshots. The paired and collector runs total **108 backend executions /
  1,656 backend boundaries**; pytest diagnostic games are additional and are not
  included in those validator totals.
- The independent validator exited normally in **41.835s**.
  Complete source/engine guards passed at startup and before sealing. Its
  invocation, child PID, exit and stdout/stderr hashes are recorded.
- All **320 current source bindings** verify; the old **312 frozen sources**
  and **189 accepted two-team runtime sources** are unchanged. The original
  two-team capability/admission seals and submitted two-game compatibility
  evidence verify, including atomic rejection of the third team. The submitted
  before/after inventories preserve 3,405 preexisting files and show only the
  two intended handoff changes plus eight source additions and the report.

The independent run reuses the submitted fixed 18-case schedule to test exact
reproduction. Its seeds remain disjoint from the 8,192-case campaign; rerunning
them supplies no additional independent statistical sample credit. All checks
passed without production edits or changing historical evidence.

## Throughput interpretation

Independent native trials measured **4.758–4.878 games/s**;
reference trials **4.249–4.605 games/s**. The ratio of
summed reference/native times was **1.089897x**, consistent with
the submitted 1.090600x observation. This is near parity on small sequential
uniform-policy trials. Both backend timers exclude certificate/process startup
and closing global audits. It is not neural learner throughput, a broad speedup
guarantee or evidence of playing strength. No extra performance gate is imposed.

## Admission handoff

The independent acceptance uses `independent-three-team-runtime-review-v1`,
`accepted=true`, `training_admission_allowed=true` and
`learner_scaling_allowed=false`. The first flag permits a later explicit
admission action for this exact capability; it does not itself change admission.
The review sealing step calls only the read-only `reviewed` function to check
that the production admission reader consumes the acceptance. It also confirms
the submitted pending template still rejects. It does not call `issue` or the
admission CLI. An unexecuted exact CLI argument template is included in the
sealed review for the next agent.

Next: issue explicit restricted admission when requested, preserve the old
two-team path, and independently review P3AQ–P3AS learner integration before
using this pool in a bounded PPO pilot. Then measure strength against fixed
baselines with declared budgets, seeds, uncertainty and held-out separation.
No additional long validation campaign is needed for this unchanged mechanics
basis. No optimizer updates, live deployment, or broad training permission are
part of this review.
