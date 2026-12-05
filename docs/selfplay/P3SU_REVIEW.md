# P3S–P3U independent review

Completed 2026-10-15. Reviewed the three milestone reports, their source contracts, native implementation and generated build code, reference instrumentation, frozen artifacts, and fresh differential evidence.

**Assessment: no new actionable correctness defect was found or reproduced in the declared two-team diagnostic domain. P3S–P3U substantially improve dependency, logging and chance coverage. P3 remains incomplete; native training admission remains zero and playing strength remains unmeasured.**

This review adds this report and scripts/evidence under `tmp/`. It changes no runtime implementation, admission setting, source team or sealed release.

## Progress and conclusions

- **P3S:** selected Dex/format/rule dependencies now have a frozen graph and native fingerprint, with guards for descriptors, aliases, prototypes, callable identity and supported caches/lookups. The native fingerprint is built from the frozen capture rather than copied from live reference outputs. Raw protocol and `sentLogPos` compare independently, with only numeric wall-clock timestamps normalized. The logging guard argument is compositional over the supported mechanics: submission growth is bounded by 450 and backlog by 950. Fresh observed maxima below these limits support the implementation but do not replace that argument.
- **P3T:** startup replay includes all twelve original Pokemon, omitted-preview consumption, team ordering and entry callbacks, including the nested Grassy Surge sort. Post-entry comparisons identify semantic roles, half-open ranges, results and ordered words. Original reference RNG methods produce the recorded results. The primitive exact/statistical checks are useful evidence for RNG mapping and shuffle behavior; they do not discharge the actual-mechanic and combined-interaction stochastic gates.
- **P3U:** the opt-in continuous Gen5 mode carries one stream across startup and all runtime channels. Ordinary turn resets clear local trace/counter state while preserving the stream; interrupted replacements and restored snapshots retain the necessary cursor/history. Source instrumentation checks ownership and original callable identities. The legacy path remains covered. The startup stream is independently replayed before continuous execution; the implementation does not claim a single-pass replacement of the historical initializer.

The remaining unresolved battle keys are `prng` and `prngSeed`. Two names do not imply a small remaining proof: driver reachability, all supported future consumers and the complete chance contract still need closure.

The reports appropriately preserve qualifications that should remain visible in the next handoff:

- P3T's horizon campaign does not compare every prior export at every boundary; P3U adds the fuller horizon comparison.
- P3U's seven Gen5 prefix variants use current legal menus after historical scripts became illegal under the different stream. Those variants are not reproductions of the original journal bugs. The unchanged legacy scripts remain the regression evidence and were rerun here.
- `gen5_words` is the maximum observed per-game stream position, including startup, rather than the total word count across a campaign.
- Diagnostic throughput measured on different schedules cannot establish a performance regression or improvement, training throughput, or playing strength.

## Independent verification

- **1,098 self-play Python tests passed**, with no failures or skips, in 388.22 seconds.
- **83 adjacent Python tests passed** in 9.96 seconds using the established outside-sandbox route. Total: **1,181 Python tests**.
- **95 Rust test executions passed / 87 distinct tests:** 83 in P3U, ten in the unchanged dispatcher and two in P3A; eight foundation tests overlap.
- **P2 replay passed:** 240 transitions and 16 final states, envelope `79e409be012eba17cecfa74320f1179387754d5a4a54fbef86907a2159e429fd`.
- Verified **37 manifest envelopes and their listed artifact hashes**, including the final S/T/U builds/releases, named campaigns, witnesses, horizon runs, primitive checks and benchmarks. Checked **1,552 source bindings** against current files. The only four differences are the historical S/T copies of `AGENT_HANDOFF.md` and `CONTINUATION.md`, which later stages updated. No unexpected source drift was found. This does not rerun the historical whole-workspace preservation audits.

All fresh native comparisons used `tmp/selfplay-p3u-build-final-02/build-manifest.json`, file SHA-256 `d0f252113cea35426c230ac17fda8c45005f277df09b0d4734d1d3b1f87d4c42`.

### Fresh continuous Gen5 campaign

Fixed a new schedule before outcomes using project RNG **67294153**: 256 games, independent four-word uint16 constructor seeds and uint32 gameplay-choice seeds, all four team pairings, CTS/OTS, roster permutations and ordered bring-four choices. The prospective cap was 200 boundaries, with complete legal joint menus and no patches or substituted sets.

**All 256 games completed / 3,635 decision boundaries passed, with zero errors.** All 3,635 restored-stream checks passed. Comparisons included startup and semantic chance, continuous cursor/history, selected dependencies, full raw logs/requests, queue and supported future/control/callback/retention exports, projected mechanics, full journals, native/JS/Python actors, rewards and native snapshot equality/restored continuations.

Coverage included:

- 512 preview and 512 entry actor perspectives; **7,270 later and 7,270 restored actor perspectives**.
- **40,438 uniquely consumed post-entry words**, covering all fourteen semantic roles; 54,432 prefix-word comparisons. Repeated prefixes are not independent stochastic samples.
- 2,560 constructor words, 849 omitted-preview words and 596 entry words; maximum startup consumption 20, within the supported bound of 24.
- 64 living-pivot states, 819 replacement states and all 256 terminal states.
- 788 exposed pending actions, including three queued Struggle actions. No fresh queued Mega choice or modified-priority action was observed; existing targeted evidence remains necessary for those cases.
- 935,671 raw log prefix lines compared, 19 flushes, maximum backlog 526 and maximum submission growth 57. These maxima are observations.

Fresh numeric sequence SHA-256: `feee99966d70fd3bc8696379c63f409f88a155e8b0f32648d7a94da5f0c88d1e`.

### Legacy regressions and reference instrumentation cross-check

Reran the first 64 new starts in legacy mode, the legal full-game Intimidate cap fixture, and all seven unchanged original journal-repair prefixes. **65 complete games plus seven prefixes / 1,090 boundaries passed with zero errors**, including actors and restored continuations.

Legacy numeric sequence SHA-256: `48e23f76f5182eb31c0157118160488d603e46e17646184a5a513c9233384ef8`.

As a separate check on instrumentation, replayed the first 32 continuous-Gen5 games directly through the original `ReferenceBattle`, without the new static/RNG/logging instrumentation or cache prewarming. Compared the same choices, full views, raw logs, `sentLogPos`, original PRNG cursor, rewards and terminal results: **32 complete games / 431 boundaries / 990 view perspectives, zero errors**. This is a subset cross-check, not 32 additional native games, and is not an exhaustive reachability proof.

Total fresh native differential work: **321 complete games plus seven prefixes / 4,725 boundaries**. Some starts are deliberately shared between modes; these are not 321 independent constructor seeds.

Reference generation and checking overlapped other tests. Their elapsed times are not controlled performance measurements. The full historical horizon/witness campaigns, primitive statistical campaign and benchmark were hash-verified and inspected rather than freshly rerun in full.

## Remaining work before admission

These are disclosed unfinished gates, not new bug findings:

1. **Close the PRNG/driver reachability and future-state argument.** Connect the inventoried reads/writes and selected callers to the accepted facade, all supported continuations, initialization, replacements, rollback and snapshots. Explicitly justify exclusions such as unsupported RNG modes, reseeding, restart and deserialization. A lexical inventory or guarded successful trajectory alone does not establish closure.
2. **Run prospectively specified actual-mechanic and combined-interaction stochastic gates.** Cover ordering, targeting, accuracy, critical hits, damage, secondaries, statuses and Protect under their real conditional mechanics. Record denominators, expected distributions, uncertainty and multiple-comparison handling before outcomes. Primitive mapping tests and deterministic differential agreement are complementary evidence.
3. **Freeze the complete supported contract and run admission.** Preserve the required minimums of at least 1,000 full games and 100,000 checked boundaries, zero mismatches/unexplained exits, required mechanic/stochastic coverage, and an exact-team/opponent-pool/build/reference certificate. Do not aggregate historical partial-contract diagnostics into an admission claim.
4. **Then measure collection throughput and expand admitted team diversity.** The current two-team implementation is a bounded diagnostic foundation. Additional acquired teams require native mechanic coverage and certification before use. Training teams/families admitted remain **zero**; performance replication is not established.

Proceed with chance-contract closure and stochastic gates while preserving the existing comparisons. The review found no new repair that should take priority over those gates.

## Review evidence

- `tmp/review_p3su_campaign.py` and `tmp/p3su-independent-review/fresh-schedule.json`: prospective fresh campaign generator and schedule.
- `tmp/review_p3su_legacy.py` and `tmp/p3su-independent-review/legacy-schedule.json`: legacy comparisons and original regression fixtures.
- `tmp/review_p3su_uninstrumented.js`: direct original-reference cross-check.
- `tmp/review_p3su_integrity.py`: artifact and current-source verification.
- `tmp/p3su-independent-review/fresh-gen5/run-manifest.json` and `legacy-and-repairs/run-manifest.json`: frozen comparison evidence; both corresponding `errors.json` files are empty lists.
- `tmp/p3su-independent-review/uninstrumented-reference.json`: original-reference cross-check results.
- `tmp/p3su-independent-review/selfplay-tests.xml` and `adjacent-tests.xml`: Python results.
- `tmp/p3su-independent-review/integrity.json`: verified manifests and identified historical documentation differences.

Reruns should use fresh output directories. Keep these schedules for regression reproduction and select a new seed for another independent review campaign.
