# P3AO independent verdict review — 2026-10-20

**Accepted: the separate archival validation verdict passes independent review. No new blocking finding.** The previously required long-validation evidence is now complete for the frozen two-team domain. The next substantive work is restricted training admission and runtime integration, followed by a small collector/training pilot. There is no reason to repeat the same statistical campaign on this unchanged engine merely to obtain another pass.

This is acceptance of the validation evidence, not automatic corpus admission, full P3 completion or a playing-strength result. P3AL remains closed and failed. P3AO is a separate verdict over the original execution under the independently accepted attribution repair and reassessment contract. Training admission remains zero; strength remains unmeasured.

The independent audit verified:

- The exact accepted candidate03, 175-source inventory, one output destination, two-worker allocation, launch arguments, invocation and command/log bindings. Durable host and assessment exits are both zero; the temporary power request was released.
- The final release and assessment envelopes and **every listed output artifact**, including exact output membership. There are no retained failure records. The completion journal contains exactly one verified result for each of the **384** shards.
- All 384 shard records against the frozen catalogue, original result identities, native comparison counters and expected schedule rows. Their **6,144 unique complete games / 156,311 boundaries** reconcile with the globally ordered sample set, native word totals and final verdict.
- All **3,176,347 annotation receipts**, including their per-game hash chains, valid ordered boundary/ordinal locators, scopes, derived-recipe hashes and linkage to the selected application samples. This includes **2,395,505** cropped windows and **33,492** selected application locators. Approximately 1.18 GB of receipt bytes were verified.
- Independent recomputation of all **22** statistics from the sealed complete sample set, reproducing the saved statistics exactly. Coverage missing, precision missing and distribution rejections are all empty. The unchanged decision function reproduces `validation_pass=true` with no failure reasons.
- The original failed P3AL release remains intact. No new battles, duplicate samples, diagnostic pooling, sample extension or admission credit were introduced.

The accepted assessment's per-shard EOF checks verified **54,913,168,030 original reference bytes**. This review verifies the complete sealed execution/output evidence and receipt chains; it did **not** reread all 54.9 GB or rerun the 23-minute sampler. That distinction is recorded in the independent audit. The implementation and its bounded replay were independently reviewed at P3AN and all 175 source bindings remain unchanged. Broad Python/Rust suites were not rerun for this result-only milestone.

The statistical pass has comfortable coverage under the existing design: the smallest eligible cell is thaw, with **739 games** against the minimum 64. Its interval width is approximately **0.1024**, below the 0.20 limit. Thaw also has the smallest nominal p-value, approximately **0.02717**; it passes the predeclared family threshold of `0.01 / 22`. No threshold was relaxed. These are the accepted ideal-uniform-word diagnostic tests, not a new proof that Gen5 draws are conditionally IID.

The **23.36-minute** measured runtime is below the provisional 35–60 minute estimate. This is archival verification throughput, not battle generation, neural inference or learner throughput. No further archival optimization is needed to unblock the next stage.

The separate acceptance record is `tmp/p3ao-independent-review-01/acceptance/run-manifest.json`. It binds the P3AO assessment SHA-256 `6fee1d95acc1fbd9072be6e50f6f5f0f37adc7e84c70bd76a3b49ab767424ff1`, final release, accepted P3AN contract/implementation, build, cohort, gates and this review. It leaves `training_admitted=false` and does not edit historical certificates or activate the production basis.

The two validated teams exactly match the existing verified training corpus: source-team bindings, runtime projections, move order and split all agree. Their semantic IDs are:

- `0abc5f03067dbc5df1659e2aa10c0fd582f25aa32bf122a463ce22aecb0d2bd6`
- `6cf07545295d708b6b223386abd662ab24cc3b489f925a1d1c458aae3462a0c8`

The campaign covers all four ordered pairings: 0/0 (2,496 games), 1/0 (1,344), 0/1 (1,344), and 1/1 (960); CTS and OTS each have 3,072 games. This supports the exact frozen pool. It does not admit all **1,250** teams in the training corpus or certify new moves, abilities, spreads or roster substitutions.

The remaining admission gap is concrete and intentional:

- `CapabilityGate` in `src/doubles/selfplay/admission.py` still consumes the old roster-initialization build/capability schema. Its guard cannot turn that build into a battle backend.
- `GeneralRosterPool.reset_training` in `src/doubles/selfplay/general_state.py` unconditionally rejects battle training even after a pool check.
- The validated native transition wrappers remain diagnostic APIs; for example, `NativeRetentionPool` requires the historical unadmitted build metadata. Changing those old metadata flags would conflict with their guards and destroy the historical meaning of the artifacts.

The next work package should therefore deliver one narrow, usable integration:

1. Add a separately versioned capability certificate and training adapter for **only the two exact team bindings and their reviewed opponent pool**. Bind this accepted verdict, the unchanged native DLL/build/source capsule, engine, corpus, semantic-closure/future-state/rare-mechanic evidence, CTS/OTS modes and supported operations. Preserve the original roster gate and diagnostic artifacts. Refuse unknown teams, changed sets, modes, certificate drift or unsupported mechanics before mutating state.
2. Expose the normal preview, reset, legal joint-action, step, reward, terminal and owned snapshot/restore behavior through the adapter. Keep trusted state, opponent-private data, chance words and audit diagnostics outside learner observations. A learner rollout must work without invoking the reference simulator or consuming archived trajectories as environment transitions.
3. Test the adapter's positive and negative paths, both player orientations and information modes, invalid/stale choices without partial mutation, terminal versus administrative cutoff handling, independent environment seeds and resets, and owned snapshot continuation. Add bounded differential checks for adapter changes; do not obtain admission by deleting old rejection tests or relabeling diagnostic runs.
4. Measure the actual complete-game collector path, including observation encoding, legal-action enumeration, Python transfer, resets and eventual inference, against the reference on the same workload. The archival rate is not evidence for this throughput gate.
5. After that restricted integration passes review, explicitly admit those two teams and run the smallest end-to-end collection/PPO/evaluation smoke pilot. Treat it as a pipeline check, not a strength claim. Keep the held-out corpus protected and report learning metrics separately from simulator validation.
6. Expand diversity by ranking the remaining training-corpus teams by additional unsupported mechanic requirements and family coverage. Admit each expanded pool through capability and interaction evidence. Do not infer support for the remaining 1,248 teams from the two-team result.

The review evidence is in `tmp/p3ao-independent-review-01/review.json`, the separate acceptance and sealed review manifest. Handoff/continuation are updated; frozen sources, active basis, original verdicts and monitoring configuration were left unchanged.
