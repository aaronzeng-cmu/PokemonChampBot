# P3AC–P3AF review repair and accepted validation basis

2026-10-17. Implements the actionable finding in [P3ACAF_REVIEW.md](P3ACAF_REVIEW.md), following the user's instruction to proceed.

**The archive statistics source-binding gap is repaired. A separate accepted validation contract now binds the independent source/R3/rare-gate review, repaired consumer and exact implementation. It is ready for a newly frozen campaign; it is not an admission certificate. Training/admission counts remain zero.**

## Statistical replay repair

`archive_statistics_contract.py` defines 17 explicit implementation/configuration dependencies. The checker verifies them before sampling, verifies them again before sealing, and copies their exact source bytes into the result along with the replay contract and guard implementation. Available original run bindings must agree. Python, NumPy and SciPy versions are pinned and recorded.

The original archives did not bind every transitive statistical dependency. `config/selfplay/archive_statistics_replay.json` supplies the missing fingerprints explicitly: all 17 were checked against the preserved `tmp/selfplay-p3af-start-01/source.json` inventory before the new contract was written. The required primary sampler binding must still exist in each original run. Results enumerate the supplemented historical bindings instead of pretending those files were part of the original capsule. The inventory/review references are provenance; decoding a relocated archive does not need to open those old paths.

Both the optional-baseline and no-baseline routes enforce the source guard. Changing sampler/application code before replay rejects before sampling; changes detected during replay reject before a result directory is sealed. Archive-only byte verification/decoding remains independent of the current simulator and statistical implementation.

Preserved archives replay exactly:

- Historical P3AE archive: eight games / 229 boundaries / 4,142 words, identical samples, receipts and statistical verdict.
- Fresh independent-review archive: eight games / 209 boundaries / 4,209 words, identical samples, receipts and statistical verdict.

These are duplicate executions with zero new game or admission credit. Old reports, archive versions and seals are unchanged. Existing numeric results were not repaired or replaced.

## Separate accepted contract

`config/selfplay/accepted_validation_contract.json` records the review's scoped engineering acceptance for the unchanged exact two-team P3AA build and reference. It binds:

- The independent review and exact connected source contract.
- The separately sealed **27-field R3 influence supplement**.
- Rare Protect replacement and the ordinary 22-cell ideal-IID diagnostic interpretation.
- The repaired replay contract and its passing evidence.
- **133 current source bindings**, including the complete comparison/controller path and the new guards/tests.

Contract SHA-256: `9274a6a13b723317f0a7e652804f4c4a748d1b03af5f2e2ddf288104b102e351`.

`check_selfplay_accepted_contract.py` verifies those inputs, current source hashes, the native build and original engine inventory, the future-state supplement and repair evidence. It also checks that the old proposal remains pending and the original statistical family remains failed. Acceptance cannot be resealed into historical sample credit, a conditional-IID theorem or a completed training certificate.

The accepted artifact's explicit status is **`not_frozen`**. It establishes the basis for new validation; it does not convert the old pending preparations/controller or any historical diagnostics into an admission campaign. A separate campaign freeze and final assessment must enforce the new accepted obligations.

## Validation

- **72 targeted tests passed**: 48 existing archive tests plus 24 new statistical-consumer tests, 9.81 seconds. They cover every dependency's fingerprint, original sampler mismatch/missing binding, runtime drift, pre-sampling rejection, mid-replay drift and complete successful source capsules.
- **10 accepted-contract tests passed**, 16.66 seconds: reviewed inputs and R3 presence, rejection of weaker floors, missing sources, changed review fingerprints, training/historical-credit promotion and conditional-IID claims.
- Both complete archived statistical replay/parity checks passed with the repaired implementation.
- The accepted-contract CLI check passed and produced `tmp/p3acaf-independent-review/accepted-contract/run-manifest.json`.

The preceding review's complete **1,604 self-play + 83 adjacent** run, 105 Rust executions, fresh eight-game native/original integration, native archive replay and P2 replay are documented in the review. They preceded this repair and are not represented as a new full-suite invocation after the patch. No native mechanics or library changed, so native validation was not repeated for the Python provenance change.

Repair evidence: `tmp/p3acaf-independent-review/repair-evidence/run-manifest.json`, SHA-256 `ee15a002ffa8b9e3327245a61fd00a5588f0066e3a4573c8563a98c35feb5b99`. Historical and fresh parity outputs are `repaired-historical-statistics` and `repaired-fresh-statistics` under the same review directory. Test XML is `repair-targeted-tests.xml` and `accepted-contract-tests.xml`.

## Next step

Freeze a genuinely new complete schedule against the accepted contract, then run and assess **at least 1,000 full games / 100,000 boundaries**, every required ordinary/statistical/mechanic/actor/journal/state/restored gate, zero mismatches and no unexplained exits. Preserve failed attempts and recoveries; do not substitute passing shards or reuse old seeds/results. The ordinary null remains a diagnostic assumption. Collection throughput, certified diversity and training follow successful admission.

No admission campaign, training, paid compute, ladder, deployment or emulator interaction was performed by this repair. Only review/repair files and handoff prefixes changed; unrelated work and all historical seals remain preserved.
