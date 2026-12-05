# P3BL: bounded evaluation memory repair and complete validation

Completed 2026-10-26T10:49:38.023470-04:00. This is a self-validated repair package, not independent technical acceptance. The failed P3BK run remains closed and unpromoted.

## Cause and implementation

P3BK stopped during the third case's uniform holdout collection. It had already serialized576 initial-baseline games. The evaluator retained that full trajectory list while collecting the next576; its collector also retained every completed game. The old audit loaded full evaluation groups as well. The saved host recorded8,598,814,720 RSS bytes, above its8GiB limit, and durable worker15/outer1/CLI1 exits.

Collection and auditing now use a frozen64-game bound. Each chunk runs in a separate function scope so trajectories, policy generators and collector references are released before the next chunk or baseline starts. Only compact receipts/outcomes grow with the schedule. New storage writes the original flat game files and index format; hash, size, membership, schedule, semantic, completeness, behavior and outcome checks remain required. Neither the accepted pilot/runtime nor the PPO objective, actor observations, optimizer schedule or statistical gates changed.

The prospective proposal has345 source bindings.339 of342 previous active source files are unchanged. Changes to existing files are limited to the experiment evaluator/auditor, its design validator and experimental configuration. All327 accepted execution sources and3 separate pilot-auditor sources remain unchanged. Original source capsules, approvals, failed evidence, claim and passive helpers are preserved.

## Validation and exact receipts

- 183 distinct targeted tests pass. New controls prove trajectory release before every chunk and baseline, byte-identical flat storage, and rejection of corrupted/missing/foreign/partial artifacts. The initial test command failed to create its sandbox temporary directory; its64 setup errors and119 passes remain preserved. The successful full rerun uses a workspace-local temporary directory.
- The completed memory diagnostic verifies1584 backend executions / 20425 boundaries, including1152 full evaluation games,144 bounded paired games,144 unchunked control games,72 recovery executions and72 learned native/reference parity executions. The paired controls preserve every semantic trajectory; maximum log-probability/value deviations are{'old_log_probability': 9.5367431640625e-07, 'old_value': 1.4901161193847656e-07}.
- All1296 new bounded evaluation outcomes are re-audited, plus1152 historical holdout outcomes read from preserved files. Historical data has no completion or learning credit in a new run. Fresh-process recovery and all36 learned parity strata pass.
- The separate production diagnostic and passive behavior/GAE/RNG audit verify340 executions / 4633 boundaries. Both current production child recovery and memory-diagnostic child recovery have durable integer-zero exits.
- The completed diagnostic's sampled process-tree RSS peaks at3.707GiB under the unchanged8GiB cap. The full576-context baseline files each report a maximum64 resident completed games. This is measured diagnostic evidence, not a proof that every future seed fits in RAM; the production hard guard remains required.
- Measured full evaluation collection is3.486 games/s; collection plus serialization/indexing is2.322 games/s. Total guarded memory-diagnostic wall is1135.52s, observed CPU is1117.56s. These are diagnostic costs on a frozen learned policy, not PPO training throughput or competitive strength.

The first memory diagnostic completed all1440 evaluation/control executions and the full evaluation audits, but its900-second internal window expired during parity. Its failed verdict and committed prefixes are preserved separately and receive no successful-sample credit. The validation utility now has an1800-second window, a separate1860-second outer guard, and fresh diagnostic seeds. The second attempt completed all gates. The long experiment's12-hour wall and8GiB RSS limits did not change. Both production diagnostic candidates and audits are retained; only the final proposal's complete evidence is the current repair result.

Exact current manifests:

- Proposal: `tmp/selfplay-p3bl-experiment-proposal-02/run-manifest.json`, SHA256 `5c0f02502d760ca2a389a1944220635af800e7f4ee348cf79dbaf3224f5ae0df`; canonical run identity `32797d5c131c49e7b5bf60d71b319cf0`. Launch is unapproved; output/claim/host/outer/audit directories are absent.
- Memory diagnostic: `tmp/selfplay-p3bl-memory-diagnostic-02/run-manifest.json`.
- Production diagnostic: `tmp/selfplay-p3bl-production-diagnostic-02/run-manifest.json`.
- Production audit: `tmp/selfplay-p3bl-production-diagnostic-audit-02/run-manifest.json`.
- Failed diagnostic preservation: `tmp/selfplay-p3bl-diagnostic-failure-01/failure-receipt.json`.
- Consolidated release: `tmp/selfplay-p3bl-final-release-02/run-manifest.json`.

All invocations, wall/CPU/RSS samples, actual exits and power-release records are in `tmp/selfplay-p3bl-start-01/`. The final audit recomputes receipt counts and verifies every sealed artifact hash and failed diagnostic preservation entry. It rejects the old one-use launch approval against the new proposal. No learning host was launched and no old sample was resumed, pooled or promoted.

## Runtime/resource planning and continuation

Keep7–11 hours provisional for a fresh full experiment, including its final audit; announce a concrete Eastern-time start/finish window after launch approval and refreshed resources. The original three training prefixes spent about9–11% of recorded collection/serialization/packing/update time in optimizer updates; CUDA is already enabled. The memory repair addresses CPU trajectory retention. An isolated GPU-gradient speedup is not whole-pipeline acceleration.

Original complete cases used1.73–1.75GB of artifacts each; the third partial case already used2.02GB before its uniform holdout/parity completed. Six comparable cases project roughly11–13GB. The current12GiB output cap therefore has limited margin; review whether to raise the prospective local artifact cap before freezing a fresh launch, rather than silently changing it during execution. No paid compute is requested or inferred.

Next consequential decision: review this complete repair and the exact fresh-run resource budget/authority. If accepted, issue a new canonical one-use approval, refresh process/RAM/disk/AC/GPU checks, announce the execution window, then complete all six runs/recovery/evaluation/audit together. Never resume or replace P3BK. This package issues no launch authority. Native admission remains3; the32-family reference cohort remains unadmitted; competitive strength is unmeasured. There is no completed multi-seed learning verdict to report from the failed primary experiment.

## Source-preservation label correction

The first sealed repair report counted the three pilot-auditor files plus the unchanged execution roadmap as four auditor sources. Release01 remains preserved; release02 corrects that label to three auditor sources plus the roadmap. All four hashes were verified in both audits; no runtime code, samples, gates or verdict changed.

## Approved artifact-cap revision — 2026-10-26T11:23:08.572724-04:00

The user selected **24 GiB** of local artifact allowance, explicitly without launching. Proposal03 changes only `output_bytes` from12GiB to24GiB. Its source snapshot contains345 files; the344 non-config hashes, schedules, game/update counts, learner settings and all other resource limits match proposal02 exactly. Five targeted hard-limit/accounting checks pass. No new battles or optimizer steps ran.

Current proposal: `tmp/selfplay-p3bl-experiment-proposal-03/run-manifest.json`, SHA256 `0e609d9d33b2dbd3ab44165f905fd88c55caedc52e1d9ea75fd6894fcf6d85a7`. Cap-only receipt: `tmp/selfplay-p3bl-artifact-cap-revision-01/run-manifest.json`. The older sealed repair/diagnostic receipts remain bound to proposal02; this revision claims neither fresh execution nor technical acceptance. Review and bind the cap-only lineage or execute a bounded production diagnostic under03 before issuing launch approval. The canonical output and claim remain absent.
