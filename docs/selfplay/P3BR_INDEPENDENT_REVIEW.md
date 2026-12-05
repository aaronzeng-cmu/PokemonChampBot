# P3BR independent review — 2026-10-29

The reference request-correction repair passes this review. No blocking implementation defect was found in the reviewed correction, held-choice, trajectory or replay paths. This accepts the bounded repair and its explicit information-decision semantics. It does not constitute executable acceptance of an as-yet-unfrozen replacement proposal or authorize a long run.

Reviewed release: `tmp/selfplay-p3br-final-release-01/run-manifest.json`, SHA256 `927a643b665e4e7a689688d61903ce2f59554ebbb0fd125b17ad1b548e5c3da5`. Independent evidence and command receipts are in `tmp/p3br-independent-review-01/`; the sealed review is `tmp/p3br-independent-review-01/review/run-manifest.json`.

## Independent checks

- Re-ran the six targeted test files: **291 passed**, one warning. Guarded command: 37.74 seconds.
- Verified sealed completion/release/diagnostic membership and hashes, the **387-source** repair basis, and preservation of all **360** base sources.
- Read and checked every saved game, its semantic hash, both player streams and correction trace: **774 stored executions / 9,110 boundaries**. Checked **256 original/cached trajectory pairs** and the schedule's 32-family × CTS/OTS × learner-side coverage.
- Recomputed both saved PPO update audits, including behavior probabilities/values, expanded learner GAE, checkpoint/model/optimizer boundaries, RNG advancement and final objective diagnostics. Each covers 64 games and two stored optimizer steps. This review performed no optimizer update; intermediate gradients were not independently replayed.
- Replayed both stored corrected-game copies against the raw reference: **two replay executions / 28 boundaries**. These are the original and cold-recovered copies of the same 14-boundary case, not two independent correction encounters or strength samples.
- Checked saved cold-recovery artifacts and durable successful exits/power releases. Both architecture recoveries match their saved target, game hashes and learning receipts; the inside-correction recovery matches the original game's hash. The review did not run three additional cold workers.
- Independently reconstructed the replacement eligibility list: **87** eligible unexposed families, with the same first **16** candidates. All previous exposures, including all 16 failed-campaign final families, are excluded. Proposed primary training seeds differ from the failed proposal's training seeds.
- The guarded evidence command completed normally in **116.37 seconds**, with no surviving descendants. No source repair, new primary training, checkpoint promotion, admission change or long launch occurred.

## Contract assessment and limits

The adapter accepts a correction only when the simulator reports zero rewards and zero completed turns, the unaffected actor remains identical, and the affected actor changes only its request revision/menu. Collection keeps the unaffected player's choice and sampling state. It credits the affected player's rejected choice once, at reward zero, then resamples from the corrected request. The journal reconstructs held choices during recovery; failed attempts are retained as evidence and rejected as resumable checkpoints.

This intentionally uses a per-player decision clock: the correction introduces another discount/GAE step for the corrected player. It is a learning-law change, not just a simulator parity fix. That law is explicit and internally consistent in the reviewed implementation. The stream validator detects removal of both correction tags and trace, while production packing and passive auditing require complete raw-reference replay for corrected games.

The live evidence contains one unique naturally occurring correction, on the opponent side. The repeated/alternating/both-side cases are regression controls; the two ordinary learner-update batches do not establish broad incidence or learning quality for corrected learner decisions. Add an explicit corrected-learner packing/GAE check for both model representations to the consolidated preflight; it can reuse existing training actors and need not become another campaign or review phase.

## Remaining integration condition

`tactical_protocol.accepted()` requires complete proposal-bound integration diagnostics or the existing narrow diagnostic bridge. `tactical_coverage_bridge.compatible()` deliberately forbids collector/learning-contract changes and changes to the design, pool and schedule. P3BR's repair evidence has a different schema and scope. Adding the two correction-acceptance flags to an old review cannot make it valid for a fresh proposal.

This rejection is correct and is not a defect in P3BR. There is currently no executable acceptance for the replacement campaign. Do not weaken the old bridge or treat this prose review as satisfying that gate.

## One consolidated next step

Prepare the complete replacement campaign and its acceptance evidence together, rather than opening another series of small phases:

1. Freeze a new canonical run/claim, source basis, three training seeds, schedule and the 16 metadata-selected final families. Preserve the failed run, consumed claim and complete exposure history. Do not tune on the new final families.
2. Regenerate the teacher-data contract from existing training-family actors and retain parent/model lineage. Carry the explicit correction/held-choice law into every checkpoint and acceptance binding.
3. Prefer the existing full integration diagnostic and independent audit on this fresh proposal: it already has an executable acceptance path and avoids designing another bridge. Reuse old evidence only through an explicit, narrowly validated supplement that covers the semantic change and fresh scope; the parity-only bridge is unsuitable. Include corrected-learner packing/GAE, held RNG, recovery, all four arms, both representations, teacher isolation and missing-trace rejection in this same preflight.
4. Measure representative train/development work, including correction replay audit cost. Bind an updated execution/resource budget and announce the actual expected window. Keep execution, audit and source-verification durations separate. Do not recycle the historical 8–11 hour estimate as a current measurement.
5. Present one sealed, exact-proposal integration package and compute window for final review and the separate exact-run launch grant. Then execute the complete matched experiment once under that grant, with no intermediate approval requests for already-covered routine checks.

The purpose of that experiment remains tactical improvement and generalization against the stronger heuristic and frozen predecessors. Additional simulator correctness evidence alone does not establish strength. Admission remains **3 native / 32 reference teams**; competitive strength remains **unmeasured**.
