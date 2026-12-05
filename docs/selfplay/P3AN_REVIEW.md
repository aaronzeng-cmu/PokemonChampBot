# P3AN independent review — 2026-10-20

**No new blocking defect found. I accept candidate03 for one separately recorded archival reassessment, using two workers and the exact destination bound by the acceptance record.** The implementation satisfies the separate-route requirements from P3AM_REVIEW.md. Another development milestone or another battle campaign is not needed before the remaining launch checks.

This accepts the implementation, contract and bounded evidence. The full 6,144-game archival family remains unassessed. P3AL remains closed and failed, the active production basis remains pending and unchanged, training admission remains zero, and playing strength is unmeasured. No long job or monitor was started during this review.

Independent validation:

- **288 targeted Python tests passed**: 107 archival tests and 181 attribution, statistical, production, binding and host regressions.
- **Three additional synthetic completion tests passed**, exercising successful and statistically rejected final seals, preserved non-admission flags, deterministic sample ordering, rejection of output reuse, and durable failure without a verdict. These isolate the final orchestration branch; they are not a full historical reassessment or evidence of statistical success.
- Reconstructed the candidate's complete original catalogue from P3AL's frozen schedule, lane preparations and journals. All **384 single-attempt shards**, command/invocation bindings, recorded exits, required comparison counters, source memberships and schedule partitions reconcile to **6,144 games / 156,311 boundaries**. The candidate's original source map, source capsule, build, historical proof inputs and repaired production source map match those originals.
- Verified the candidate, milestone release, both sealed benchmark versions and pinned engine. All **175 current source bindings** match; all project-local modules observed during the independent audit are included. The original 170 production bindings and active basis are unchanged.
- Independently ran the same fixed four-shard subset with two workers: **64 distinct historical games / 1,718 boundaries**, including complete artifact and reference-byte verification for those shards. Samples, all 22 statistical results, complete per-game lineage records and annotation receipt hashes exactly match all four prior encoder/worker benchmark cases. No battles were executed and no independent sample credit was added.
- Inspected the bound 16-game observer/port parity evidence and its implementation: it compares complete transformed trajectories with only the accepted wall-clock/debug-location normalization and preserves all 15 unaffected complete-game samples. The port's unit tests independently compare its windows against the accepted JavaScript observer.

The full 54,913,168,030-byte reference corpus was **not** deeply verified in this review. All 384 reference files must still pass the accepted assessment's streaming hash, exact game identity/order, full comparison and application checks before it can produce a passing archival verdict. Metadata totals are not a substitute for that work.

The implementation preserves the relevant trust boundaries. Original sources are checked as immutable historical data; it does not load them as executable code or bypass current source guards. Each transformed annotation must agree with the original step log and absolute positions before applying the accepted action-boundary rule. It preserves original context and raw windows and emits hashes identifying each transformation. The whole reference hash is checked at EOF, so partial work cannot become a valid shard. The unchanged sampler still checks every application, including blocked and unsampled opportunities, before first-eligible selection and the unchanged 22-cell family evaluation.

The full-assessment entry point rejects the production-only repair acceptance before reference processing. Its separate approval binds the exact contract, source digest, original repair acceptance, requirements, output and worker allocation. Reusing an existing destination rejects. Worker/orchestrator errors retain failed evidence, and even a statistically passing final seal leaves training admission and complete admission certification false. A successful CLI exit means a verdict was written; consumers must inspect `validation_pass` and `failure_reasons`, not infer validation success from exit zero alone.

Acceptance is recorded at `tmp/p3an-independent-review-01/acceptance/run-manifest.json`, schema `independent-archival-reassessment-acceptance-v1`. It binds:

- Candidate `tmp/selfplay-p3an-contract-03/run-manifest.json`, SHA-256 `fcd2ac38b2ef2c61c60db384121b15e39a4ef16ccf0b430fa54b97f4f30b67c5`.
- Source digest `af3d2d301a2effe00c41361fa75d82eb44f40a94cad425eed8f4c29b08fb5843`, the existing repair acceptance and unchanged requirements.
- One new output: `tmp/selfplay-p3ao-archival-assessment-01`; **two workers, maximum one attempt**. This destination was unused at acceptance.

Do not activate or edit the production basis for this route. Do not edit candidate03, its inputs or its bound sources. The acceptance is limited to these exact bytes and destination; a changed implementation or replacement attempt needs a separate disposition.

The independent two-worker subset took **15.061 seconds**, consistent with the reported 15.028 seconds. The reported **35–60 minute** full-run range remains a reasonable provisional allowance using the disclosed scaling/margins and assumed cold-I/O rate. It is not a measured full-run guarantee. The reported 3.11-fold processing improvement compares encoders on the same small historical subset; it is not a simulator or training speedup.

Before execution, refresh free disk, available RAM and competing workload, verify that the destination is still unused, and announce the actual start time and estimated finish window. Keep at least 64 GiB free disk, comfortably more than 2 GiB available RAM for the measured two-worker allocation, and the machine awake and plugged in. The benchmark checks RAM, but `assess` does not provide the production host's power-management wrapper; the launch procedure must supply the awake requirement and durable outer command/exit capture. GPU acceleration is unnecessary for this JSON, hashing and statistical pipeline.

The next agent can run the following **after those checks and the prelaunch warning**, using the PokemonChampBot Python environment:

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -u scripts/reassess_selfplay_archive.py assess --contract tmp/selfplay-p3an-contract-03/run-manifest.json --out tmp/selfplay-p3ao-archival-assessment-01 --acceptance tmp/p3an-independent-review-01/acceptance/run-manifest.json --workers 2
```

Capture invocation, stdout, stderr, duration and actual outer exit in a separate durable launch folder. Missing exits remain uncertain. On failure retain the attempt and stop; do not retry, replace shards, pool diagnostics, change gates or extend the sample. On completion, independently verify the sealed outputs and all unchanged gates, preserve P3AL's original failed verdict, and then decide explicit team admission. Admission expansion and a small collection/training/held-out evaluation pilot are the next substantive milestones; this two-team validation does not resolve diversity or demonstrate replicated playing strength.

Review evidence is under `tmp/p3an-independent-review-01`: `review.json`, `tests.xml`, `completion-tests.xml`, the bounded replay, acceptance capsule and sealed review manifest. Production sources, the active basis and original campaign evidence were not modified.
