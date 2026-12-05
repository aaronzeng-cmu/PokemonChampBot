# P3BB final review package — 2026-10-22T15:40:51.085585-04:00

Use the **309-source proposal-02 and final-release-02**. They supersede the first
307-source prepared proposal/release, which remain intact as historical evidence.
No representative benchmark ran and no new battles or native transitions were
executed. Admission remains two teams and strength remains unmeasured.

## Ready for review

The executable proposal covers 128 fresh cases, repeated at two and four lanes
(256 executions total). All shards contain eight games. There are 64 CTS and
64 OTS cases; both interaction and uniform policies cover all 18 mode/ordered-
pair strata exactly once. All other policies cover both modes. The schedule,
9,089 exclusions and both balanced allocations match the first proposal exactly.
These are fixed project challenge defaults; their weights differ from the long
proposal, so they do not establish its runtime or worst-case memory bound.

All 302 originally frozen sources and all 307 first-proposal sources are
unchanged. Two added files correct the scope metadata and test it. Existing
controllers, native build, original comparator, strict comparisons, observers,
statistics and regulation switch are preserved. The isolated comparator is
unused by both the active runtime and the proposed representative execution.

## Timing scope correction found before execution

Final inspection found that the prepared bridge measures preparation and
through-verification duration separately for each configuration, while inherited
labels described those fields as run-wide. The common host timer itself was
correct. This was caught before any execution or acceptance of the new proposal.

`review_gated_selfplay_representative_scopes.py` preserves every function AST from
the first bridge. It changes the proposal/acceptance schema, adds the two source
bindings, and gives the phase labels their precise meaning:

- Preparation starts at each configuration's setup and excludes shared preflight.
- Host execution uses a common parent timer including launch skew, before audits.
- Strict post-run auditing and final source verification remain separate.
- Through-verification spans that configuration's setup through source guard.
- The complete external command receipt includes shared authority/input preflight,
  both configurations, all serialization and sealing. It is required at launch.

The v2 schema binds the corrected timing protocol and exact source digest, so
older representative or 32-game approval cannot authorize this revision.
Real CLI checks rejected missing acceptance and old P3AZ acceptance, with durable
exit 1 before any output/job creation. No acceptance was self-issued.

## Verification and optimization decision

**275 distinct targeted Python tests passed**, with 727 successful test
executions across recorded suites. The final scopes suite passed 144 cases,
including complete synthetic orchestration, longer audits, launch skew and
failed/incomplete result rejection. The first scope-test collection failed
because this environment resolves `tests` to a different package; explicit
loading of the already-bound helper file fixed that harness import. Its XML,
logs and actual exit 2 are retained. No assertion failure or failed battle occurred.

The prior offline experiment is unchanged: 224 distinct saved games, 5,509
receipts, 5,733 equal startup/boundary frame pairs and 2,183 negative mutations
all produce identical first-difference results. It completed in about 2m25s.
Eight counterbalanced trials on 64 saved frames gave a **1.030527x** isolated
median ratio. That gain is insufficient reason to promote the candidate; keep
it out of production. This checks reference DTO shapes and injected differences,
not full persisted native/reference pairs or an all-state theorem. No pipeline
speedup, new strength or native replay is claimed.

The P3BA fixed 32-case measured result also remains available for review:
72.869438s host execution versus 88.840915s balanced-two (1.219179x observed).
Its full command took 118.944883s and all trajectories, statistical results,
exits and power releases passed audit. That single earlier workload does not
remove the need to check actual shard size and omitted strata.

## Exact artifacts and next gate

- Current proposal: `tmp/selfplay-p3bb-representative-proposal-02/run-manifest.json`
  SHA256 `aeb6eb1897bafa5aa085095568d6bdd23c079d36b54b9ef3fdf6cf5e7a68e3e1`.
- Current release: `tmp/selfplay-p3bb-final-release-02/run-manifest.json`.
- Offline evidence: `tmp/selfplay-p3bb-comparator-evidence-01/run-manifest.json`
  SHA256 `3c7ffaa69a7401a7702ac75009e3bcedea921002f3ee37530d6a5bfff3128743`.
- Original detailed experiment report:
  `docs/selfplay/P3BB_REPRESENTATIVE_PREPARATION.md`.
- All successful and failed invocations/XML/logs/actual exits:
  `tmp/selfplay-p3bb-start-01/`.
- Durable final completion: `tmp/selfplay-p3bb-completion-01/run-manifest.json`.

Independent review should cover the P3BA measured basis and this exact scoped
bridge. The required acceptance schema is `independent-representative-eight-game-benchmark-scopes-acceptance-v2`;
exact fields and unexecuted command arguments are in the release continuation.
It permits only 128 fixed cases repeated twice, 256 executions, at most four
lanes, eight-game shards, one attempt, zero statistical/admission credit.
After acceptance, refresh resources and announce a launch window. A provisional
10–20 minute planning allowance needs that refresh; no new benchmark is scheduled.

The 8,192-game campaign remains unapproved and unstarted. Complete source/rare-
Protect transfer, actual long controller/assessment/schedule/concurrency/resource/
window acceptance and final verdict review are still required. No samples are
pooled or extended. No learner scaling, new admission, paid compute, ladder,
live deployment, emulator input or messages were started. This package is at its
next independent review boundary.
