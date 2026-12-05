# P3ag–P3ai review: campaign readiness and runtime

2026-10-18. **Do not launch the long campaign yet.** P3ai's Struggle exporter and Windows host-sealing repairs pass this independent review, but the repaired build is not integrated into the production campaign path. One actionable readiness-check defect remains. The next useful work is a bounded integration and performance pass, followed by a new frozen campaign. Training admission remains zero; playing strength is unmeasured.

This review creates only this report and evidence under `tmp/p3ai-independent-review-01`. It does not change production sources, acceptance contracts, old schedules or campaign verdicts, and starts no admission campaign. The user's in-turn “Please proceed” continued the review and bounded profiling.

## Finding: readiness checker gives a false green [P2]

`scripts/check_selfplay_accepted_contract.py:14` unconditionally emits `ready_to_freeze_new_campaign=true` after `read_contract()`. That reader validates the accepted source list and historical build artifacts, but does not check the build's source capsule against the current native sources as production preparation does.

The current tree reproduces all three results:

- Accepted-contract checker: `ready_to_freeze_new_campaign=true`.
- Production `campaign_preparation.preflight()` with accepted P3aa build: rejects `Current evidence source drift: source/tools/selfplay_general/flinch_audit.rs`.
- The same preflight with repaired P3ai build: rejects `Exact campaign foundation required`.

Evidence: `tmp/p3ai-independent-review-01/accepted-readiness/run-manifest.json` and `audit.json`. This is an operational readiness defect, not an admission bypass: the downstream checks correctly refuse execution. Fix the readiness API to distinguish “historical accepted basis is intact” from “current campaign can freeze”, and exercise the same current build/source checks before reporting the latter. Add a regression for this exact state. Do not make the checker green by dropping source verification or promoting the old contract.

## Repairs reviewed

The native change is appropriately narrow: `fa_event()` uses `bd_id(4,m)` for canonical move identity and retains the empty label for expiry. The remaining 37 generated Rust files match the old build. The restored Struggle-block regression checks `fakeout`, `struggle`, and the empty expiry label. The R4 output-erasure argument remains applicable to this output-only change; the old source proof correctly rejects changed bytes. I accept this as a scoped engineering repair, not a formal all-state equivalence proof or automatic inheritance of the old build's acceptance.

The host now excludes only the root coordination lock byte while retaining single-writer exclusion through sealing. Real Windows lock tests pass for all four run/assessment exit combinations. Final verification and sealing failures retain an error phase; a failed run cannot be overridden by an assessment. Historical inspection preserves missing host seals and unknown outer exits. No additional defect was found in these repaired paths. Keep outer stdout/stderr outside the sealed job tree, as the actual P3ah launcher did: the CLI writes its final stdout after sealing.

P3ag and P3ah remain unsuccessful closed campaigns. Their 208/5,182 and 320/7,693 successful game/boundary prefixes are diagnostic only. P3ah's partially completed failed shard earns no credit. No replay here repairs those verdicts.

## Remaining launch prerequisites

1. Create a separately reviewed basis for the repaired DLL, current source bindings and R4 supplement. Preserve the old acceptance document and failed evidence. The existing future-state proof is tied to the old build, so explicitly bind the reviewed preservation argument or regenerate the relevant supplement for the repaired build.
2. Integrate the new basis end to end. Changing one build hash is insufficient: preparation and re-reading enforce the old foundation, `campaign_execution.command_for()` invokes the old production comparator, and the JS oracle retains its original input guard. The diagnostic repair adapter already separates unchanged oracle inputs from the repaired native DLL; bring that explicitly reviewed separation into the production route. Include statistical replay dependency bindings if preparation/comparator dependencies change.
3. Run a small diagnostic through the actual prepare → controller → host → automatic assessment → inspect path, with real child processes and real Windows locks. A small schedule should finish cleanly and then fail the admission floors as expected. P3ai's host tests replace simulator calls, and its ten-game benchmark bypasses the campaign controller, so neither alone proves this integration.
4. Freeze a new schedule and allocation before outcomes. Exclude all historical seeds, including all 6,144 P3ah rows, whether executed or not. Keep every current comparison, both admission floors, all 22 ordinary cells, and the no-retry/no-pooling stopping rule. The current configuration and validator still explicitly require two lanes and the P3ah tag; a four-lane plan needs reviewed code/configuration support.
5. Before launch, provide the measured runtime range, finish window, resource assumptions and awake-machine requirements. No paid budget is implied. The temporary power request prevents idle sleep, not manual sleep or shutdown. Avoid overlapping full test suites and preservation scans with the timed campaign.

These are prerequisites for a long **validation** campaign. A successful result would still precede training admission, broader certified team diversity, collection/training throughput work and playing-strength evaluation. The current accepted domain is the exact two-team slice.

## Speed priorities

**First: balance policy work across four CPU lanes.** The verified P3ai benchmark executes the same ten games / 227 boundaries: two lanes 38.308 seconds, four lanes 24.649 seconds, a 1.554× observed gain with identical trajectories. It is a small, ordered two-then-four benchmark with no confidence interval and no full controller/assessment overhead. Treat four lanes as a candidate configuration to measure, not a proven campaign ETA.

The actual P3ah successful-shard durations show why allocation matters: mean sixteen-game shards took 82.60 seconds for contact (4 observations), 224.14 for burn (3), 114.18 for freeze (7), and 76.10 for mixed terrain/Moonblast (6). The current alternation puts contact and burn together. Simply changing `lanes=4` while retaining whole-shard round robin would put every burn shard on one lane. Prospectively rotate each policy block across lanes so every lane receives burn work, retaining the original global order for statistical assessment.

For illustration only, repeating those means across 96 template cycles implies 8.18 hours on the old slow lane versus 5.07 on the other. Perfect balance at unchanged per-shard costs would imply 6.63 hours on two lanes or 3.31 on four; naive four-way assignment still leaves a 5.98-hour burn lane. These are workload arithmetic, **not finish estimates**: four-way contention, tails, controller work and final assessment are unmeasured. Do not multiply these idealized gains by the small benchmark's gain.

Use a fixed, representative diagnostic batch containing all 64 templates, spread across full sixteen-game shards, before freezing the new allocation. Compare balanced two/four lanes, preferably reversing the order on a second repetition; record phase times, peak memory, disk growth and complete trajectory equality. If four lanes saturate CPU or memory, choose the measured best allocation. More workers are not automatically faster.

**Second: optimize strict Python comparison.** Independent profiling replayed the same ten diagnostic games with all 227 normal/restored boundaries and identical final trajectory hashes. Under `cProfile`, 52,537,841 recursive `difference()` calls consumed 46.35 seconds cumulatively; original Node reference generation took 31.88 seconds. Profiling inflates Python call costs, so these percentages are not an uninstrumented speedup estimate.

The comparator currently builds a string path for every matching scalar. A scratch implementation builds that path only when a mismatch unwinds. It preserves exact type checks, dictionary keys, list lengths and mismatch locations. On 30 separately decoded real reference boundary pairs, original/lazy/lazy/original timings were 0.193/0.130/0.136/0.196 seconds: **1.46× faster comparison-only work**. All 2,106 nested equal/mismatch cases agreed, including bool/int and int/float differences. This prototype is retained in `compare_probe.py`; production is unchanged. Before adoption, run the full negative-drift tests and real comparator replay, then rebind its source. Do not replace strict comparison with Python `==`: nested booleans and integers can compare equal.

**Third: profile serialization and repeated setup after those changes.** The same instrumented run spent 9.23 seconds cumulatively in native JSON exports and 4.08 seconds in the lexical retention inventory. The export API renders for both length and payload calls; the inventory scans Rust lines repeatedly for fields. These are concrete next candidates, but require measured parity-preserving changes. Keep source validation and evidence hashes; a cache must be keyed by the complete validated input content and must still reject drift. Do not spend this cycle rewriting the simulator for a GPU or weakening boundary checks.

The reported RTX 4080 SUPER is available for a later neural workload. This campaign runs the Node oracle, Rust transitions and Python comparison, with no model inference or CUDA tensor work. Enabling CUDA will not accelerate this existing path.

## Resources, sample size and evidence

At review time approximately 244.7 GiB was free on C:. Scaling the successful P3ah result-directory sizes by the fixed policy mix suggests roughly 52.7 GiB for 384 shard results, before other evidence, temporary files and variation. Keep the 32 GiB free reserve plus headroom for concurrent shards. This estimate is based on sizes, not a peak-RAM measurement; measure RAM in the representative concurrency benchmark.

Do not shorten the 6,144-game plan solely because the minimum game count is 1,000: the 100,000-boundary floor is separate. The historical 64-game diagnostic has nonzero eligibility in every ordinary cell; thaw was sparsest at 6/64 versus 182 nominal required eligible games. Simple scaling predicts room at 6,144 games, but realized coverage/interval widths and all distribution checks still determine the verdict. Historical samples are planning inputs only, never pooled admission evidence.

Independent checks in this review:

- 85 Python tests: host, flinch repair, connected closure and campaign orchestration.
- 91 tests in the sealed repaired native test executable.
- Ten repeated diagnostic games / 227 normal and restored boundaries: zero errors, identical per-game trajectories to the sealed smoke. Zero fresh admission samples.
- Verified P3ai release/build/regression/smoke/enabled-disabled manifests, benchmark plus its six lane manifests, and the two failed campaign assessment manifests. This is a scoped re-verification, not a claim to have rerun the prior 185-manifest preservation audit or 1,776-test suite.
- Reproduced false readiness and both production preflight rejections; retained profile and isolated comparator probe.

Detailed evidence: `tmp/p3ai-independent-review-01/audit.json`, `tests.xml`, `native-tests.txt`, `profile-top.txt`, `compare-probe.json` and `run-manifest.json`. The first audit helper invocation stopped on an incorrect schedule-key assumption (`policy` versus `mechanics_policy`); the corrected read-only extraction completed. No simulator run or historical artifact was changed by that helper correction.
