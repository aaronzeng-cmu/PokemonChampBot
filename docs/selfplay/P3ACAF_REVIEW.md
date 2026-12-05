# P3AC–P3AF independent review

Review date: 2026-10-17. Scope: the four milestone reports, connected source and future-state arguments, prospective rare Protect proposal, ordinary-family sampler, preparation/controller/archive implementations, sealed evidence and independent execution. This continues P3YAB_REVIEW.md.

**One actionable P2 finding: archive statistical replay does not bind its actual statistical implementation. No new battle-mechanics mismatch was reproduced. P3AC materially addresses the preceding source-argument gaps; P3AD–P3AF provide working campaign preparation, resume and storage. Fix the provenance issue, then record the separately accepted frozen contract rather than continuing unrelated preparation indefinitely. P3 and training admission remain incomplete.**

## Finding

### [P2] Bind the statistical code used to replay an archive

Location: `scripts/check_selfplay_archive_statistics.py:14`, and its source-copy loop at lines 27–29.

`sample` and `evaluate` come from `campaign_statistics.py`, which also delegates actual eligibility/application checks and interval calculations to `effects_statistics.py` and `mechanics_statistics.py`. However, the checker fingerprints and copies only `trace_archive.SOURCES`: five archive implementation/configuration files. It neither compares the current statistical implementations with the original run's source bindings nor records those implementations in the new result.

Consequently, changing the sampler/evaluator between archive creation and later replay can produce a newly sealed statistical report without a source-drift rejection or a binding to the changed statistical code. The optional baseline comparison catches a changed output when supplied, but does not bind the executing implementation; without that option, even output parity is not checked. Original copied run metadata describes the historical implementation, not necessarily the code executing now. The native archive consumer already performs explicit required-source checks, so the statistical consumer is weaker in this respect.

Independent evidence:

- The freshly generated `historical-archive-statistics/run-manifest.json` has exact result parity, but none of the three statistical implementation files or the ordinary-family configuration appears in its source capsule.
- `tmp/review_p3acaf_source_binding_probe.py` injects incorrect current-source fingerprint responses for those three statistical modules, without editing any production/sealed file or changing any game. The checker completes and seals a report; it performs **zero** current statistical-source fingerprint lookups. The isolated probe output is diagnostic evidence of the missing check, not another statistical campaign.

Repair: define an explicit statistical-consumer dependency set, including the sampler, application/ordering validators, family/gate configuration and calculation helpers. For historical replay, compare required current source hashes against the archived original run bindings before sampling. Record the exact executing dependency hashes/copies and check them again before sealing. If intentional recalculation under a different implementation is desired later, give it explicit new provenance and distinguish it from pinned historical replay. Keep archive-only byte verification/decoding independent of current simulator sources.

Add regressions for changed sampler/application implementation before replay, drift during replay and complete result source bindings, including the no-baseline route. Preserve P3AF's existing successful artifacts; no evidence shows their numeric results are wrong. This finding concerns reproducibility and future drift detection, not admission bypass or a newly observed simulator defect.

## Source and gate review disposition

For the **unchanged exact two-team P3AA domain**, I accept the P3AC arguments as scoped engineering premises for the next frozen admission validation. This is not a machine-checked theorem for every simulator state and does not certify additional teams, moves, policies with hidden-state access, or modified builds.

- **F0–F7:** the exact closure restricts flinch creation to Fake Out and pivoting to Parting Shot. Voluntary switches precede moves; flinch prevents a Parting Shot user from reaching its pivot; replacement choices cannot select an unforced living position. Residual expiry and faint clearing establish the next ordinary-request invariant. Terminal-before-expiry states are correctly treated as absorbing. The source argument supplies the reachable-domain premises that the old supplied clear-kernel tests lacked. The finite model is supporting evidence conditional on this source correspondence, not an automatically verified refinement proof.
- **BeforeMove:** freeze priority precedes flinch, which precedes paralysis. Defrost moves can remain frozen when flinch blocks them before their later self cure. Target resolution can consume a word before BeforeMove. The new native/original matrix exercises these distinctions directly and passes independently.
- **R0–R2:** explicit seed ownership, constructor/entry consumption, the fixed-multiplier limb argument and integer range mapping are coherent. Same-state/same-consumer/same-word induction supports equality with the pinned original generator; neither a full-period LCG nor uniform fixed-position marginals implies independent words after adaptive conditioning.
- **R3 supplement:** the 27 formerly partial classifications now have concrete influence arguments. History used for simultaneous-knockout resolution, residual phase, journal/knowledge state and cursors remain causal and retained. Constant caches are distinguished from live readers. Move-source context is overwritten before the relevant status-cure reads; cloning preserves the complete native state. The zero-unclassified-key label alone earns no acceptance.
- **R4:** the exact P3W-to-P3AA audit edits and reader inventory support output-only erasure in this domain. Events do not choose actions or draws. Clone/diagnostic equality retain the trace; resource-exhaustion equivalence is not claimed. The preceding independent enabled/disabled comparisons remain supporting evidence rather than a universal proof by sampling.

The **rare Protect replacement is acceptable for a new prospective engineering contract**, limited to the count/precision/binomial obligations for counters 81/243/729. Complete integer mapping, actual current-build transition checks and legal original/native witnesses address those cells without pretending selected seeds estimate natural frequencies. Every actual occurrence must still pass exact word/result/application/state/journal/restored-continuation checks. No further seed search is needed merely for reachability. Previous P3W/P3X verdicts and historical sample classifications stay unchanged.

The **22-cell complement is acceptable as an ideal-IID diagnostic**, with its stated minimums, precision limits and multiplicity. Its confidence/error statements are conditional on that ideal null, not a proven coverage/error guarantee under adaptively sampled deterministic Gen5 histories. Preserve that distinction in the accepted contract and final certificate. Predeclare the complete schedule, failure disposition and any stopping rule; do not selectively retain passing shards or rerun until a family passes. Actual original/native mismatches remain failures regardless of the statistical verdict.

These review dispositions apply to:

- `config/selfplay/connected_contract.json`: SHA-256 `123440728cbf776033bd20e0759079fd4d5f3c8fb3593bc14f89c0e9bf957287`.
- `tmp/selfplay-p3ac-future-01/run-manifest.json`: SHA-256 `73f82d47e78c358bb359292cf5566380a1fa51e10a63d2fdf1b7736b954468a5` (the separately bound 27-field supplement must accompany R3).
- `config/selfplay/rare_protect_replacement.json`: SHA-256 `39ddcf5fdd0487ea76af19b62a00a64fb6b2c59f63aa9cdb531f8d6f7f891fae`.
- The unchanged P3AD ordinary-family design/implementation bound by its preparation and release, subject to the interpretation above.

This review does not mutate the pending artifacts or authorize an existing preparation as admission. The current preflight rejection is correct. Record a separate accepted revision binding this review, the R3 supplement, the repaired consumer and the complete build/reference/team/opponent/driver/seed/statistical contract.

## Campaign and storage assessment

Preparation checks exact schedule partitions and rejects duplicated constructor seeds. Shard reconciliation requires each complete frozen partition exactly once, restores schedule order and checks full comparison counts. First-opportunity receipts retain failures instead of searching for a successful result; all observed mechanics, including excluded rare cells, still receive application checks.

The controller holds an OS writer lock through child execution, records immutable invocation/exit evidence, distinguishes successful zero exit from a valid result and preserves failure/recovery history. Resume is idempotent. Its shallow continuation check and nonlocking live inspection are correctly distinguished from deep status. Uncertain unfinished attempts block execution; no outer watchdog or automatic orphan recovery is promised.

Archive verification uses owned relative paths, verifies compressed and decompressed bytes, bounds expansion and record size, and checks record accounting when the iterator is exhausted. The supplied consumers exhaust it. Original traces remain retained. The native consumer pins the approved build and required sources before loading/executing it. Apart from the statistical-consumer binding issue above, no additional actionable defect was identified in these paths.

## Independent validation

- **1,604 self-play Python tests passed** in a single invocation, 435.28 seconds; **83 adjacent tests passed**, 6.74 seconds. Total **1,687**, no failures or skips. Adjacent tests used the established approved local-socket initialization route.
- **105 Rust executions / 97 distinct declared tests passed:** 93 in the freshly compiled BeforeMove fixture executable, ten legacy dispatcher and two fast tests, with eight overlapping foundation tests.
- The fresh **40-context / 80-stage / 40-private-clone BeforeMove matrix** passes on byte-identical P3AA runtime copies. It contributes zero normal games or proc samples. The unchanged 660-context Protect matrix was hash-verified, not freshly re-executed in this review.
- The connected-source checker reproduces all **13 cases, 78 resolved callback functions, 35 core functions, 15 PRNG source sites, 23,733 model states and four nonvacuous negative controls**. The separate 27-field supplement and rare-gate readiness checker rerun successfully, retaining their pending flags.
- **P2 replay:** 240 transitions / 16 final states; envelope `79e409be012eba17cecfa74320f1179387754d5a4a54fbef86907a2159e429fd`.
- Verified **27 manifest envelopes and listed artifact hashes / 459 current-source bindings**. The six differences are the expected historical handoff/continuation copies in P3AC, P3AD and P3AE releases. No unexpected drift was found. This is not a fresh whole-workspace preservation audit.

### Fresh integration

Fixed project RNG **91703641** before outcomes, preserving the eight P3AE roster/policy templates but drawing new constructor and public-choice seeds. Schedule hash: `4f8b081b6876e3c0887cbef851ced688347b954d637cad19fdece4945079f364`. Two four-game shards use unchanged P3AA build SHA-256 `388044c3c07dd3f8fe823f2a52f5e174562210f41b8808bfd4232efa61c53358`.

- **Eight fresh complete games / 209 boundaries / 4,209 unique post-entry words**, zero mismatches, including full inherited comparisons and native/source flinch plus restored continuations.
- Deep status: two successful attempts, four journal events, no failures/recoveries/unfinished attempts. Resuming both shards leaves **232 recorded files unchanged**, excluding the lock byte, and creates no child or event.
- Uninstrumented original replay: all eight games / 209 boundaries / **450 perspectives**, zero errors; these are duplicate executions, not extra games.
- Reversed and ordinary shard arrival orders produce byte-identical samples/statistics. Fresh archive creation, complete decoding and statistical replay preserve those results. Pending admission preflight rejects.

### Historical statistics and archive replay

Re-extracted the P3AD 64-game pilot through the current whole-shard checker: samples, receipts and verdict JSON exactly match the original despite reversed arrival order in the original pilot. Independently recalculated **66 tests across three separate 22-cell families** (P3AD, P3AE, this review) from selected outcomes using exact intervals/binomial tests. Counts, p-values and coverage/precision/rejection flags agree. All three families remain false for insufficient coverage/precision, with no distribution rejection. They are not pooled and earn no admission credit.

P3AF's historical eight-game archive reproduces the original samples/receipts/verdict exactly. Native replay also passes, with the original aggregate trajectory hash `0a588a2fe2262699ddf2029b3b6d79e099d64756476d099d517c2c3255686b0b`. Its repeated eight games / 229 boundaries are historical replay, not fresh full-comparison credit. Timing was run alongside other review work and is not used for a throughput comparison.

The large historical full campaigns, preservation inventories and original concurrency/crash probes were not all regenerated. Their artifacts were checked and the current fault/concurrency tests passed. P3AF's compression result is valid storage evidence; retaining originals means it does not reclaim disk. Collection throughput and playing strength remain unmeasured.

## Next implementation package

1. Repair and test statistical-consumer provenance; retain all prior archive versions/seals.
2. Record a separate accepted contract binding the scoped review decisions above, including R3 and the diagnostic-null interpretation. Keep pending artifacts immutable.
3. Freeze genuinely new complete schedules and execute the full admission gate: **at least 1,000 full games and 100,000 boundaries**, every required mechanic/statistical/actor/journal/state/restored check, zero mismatches and no unexplained exits. Bind controller failures/recoveries to the final assessment. None of the review, pilot, supplied or selected evidence counts toward it.
4. After admission, measure actual collection throughput, expand certified team diversity and start scoped training/strength evaluation. More archive infrastructure or seed hunting is not the immediate priority.

## Evidence and changes

Review helpers: `tmp/review_p3acaf_execution.py`, `review_p3acaf_integrity.py`, `review_p3acaf_checks.py`, `review_p3acaf_statistics.py`, and `review_p3acaf_source_binding_probe.py`. Results and manifests: `tmp/p3acaf-independent-review/`, including Python XML, fresh session/archive, source/gate/matrix evidence, original cross-checks, statistics recalculation and the provenance probe.

Only this report and review helpers/evidence under `tmp/` were added. No runtime repair, source-contract promotion, historical-seal modification, team admission, training or external deployment was performed. Use fresh output paths for reproduction.
