# P3ak source bindings and validation overhead — 2026-10-18

The P3AJ review's missing-runtime-binding finding is repaired. The current basis binds **168 files**, including admission scheduling/decision code, the engine validator, transition source checker and required comparison counters. One genuinely fresh 64-template diagnostic completes through the real controller, Windows host, automatic assessment and CLI inspection: **64 games / 1,620 boundaries**, all comparisons clean. Admission is rejected for unchanged floors and diagnostic status. Training admission remains zero; playing strength is unmeasured. No long campaign has been frozen or launched.

## Runtime inventory and drift rejection

The explicit historical Node/Rust/JSON/exec inputs are retained. `validation_sources.import_closure` adds local Python imports, including function-local imports and package initializers, without executing those imports. The audit found twenty omitted local files; the two inventory/test files and production-only verifier bring the addition to 23. The required source-key set is recomputed. A newly required local module invalidates the old key set; changing bound bytes invalidates the hashes. This is a conservative static Python import closure plus the established explicit non-Python/exec inputs, not a formal proof of arbitrary dynamic dependencies.

Per-walk module lookup reuse is discarded at return. It never assumes an unchanged directory between calls. A regression creates an imported file between two calls and verifies the second inventory discovers it. Real contract hash-drift tests cover all four reported gaps through basis, readiness, preflight, freeze, execution header, run and assessment entry points. These tests substitute hashes without modifying root sources, reject before execution/output and retain empty journals. The 37 new pytest cases also cover fresh engine hashes, added/removed files, path escape, outside loaded modules and duplicate paths.

The separate v2 basis binds the P3AJ review/evidence, the unchanged reviewed repaired DLL and R4/27-field preservation, current inputs, and all 168 current source hashes. Production copies and current source guards derive from that same inventory. Basis SHA-256: `cba797f1dc80338208ebfa371ae2a41fce8a75686229b8924cbfc62310fd45db`. Original 145-file basis bytes remain in `tmp/selfplay-p3ak-start-01/source/config/selfplay/repaired_validation_contract.json` and earlier sealed capsules. The original accepted contract and native build are unchanged. Current integration acceptance remains false: the earlier review explicitly did not issue independent acceptance, and this implementation does not self-issue it.

## Engine verification and corrected diagnosis

The P3AJ report's deep-prefix diagnosis was incorrect. Launch calls `audit_attempts(..., deep=False)`: it reads/hashes prior invocation, command, log and result-manifest records. Full status/assessment retains deep result verification. The new warm baseline reproduces header 3.919s, engine 3.146s, two-record shallow audit 0.0125s and deep audit 0.454s. Prior deep audits were not established as the launch bottleneck.

`engine_validation` uses the original `provenance.engine_inventory` producer specification, with full fresh discovery, resolved containment, exact path membership and content hashes on every call. It compares the resulting hashes once instead of resolving and hashing every recorded file a second time. There is no persistent engine cache, mtime shortcut or omitted before/after source check. Original P2-pinned `corpus.py` remains byte-identical; old helper/live behavior remains unchanged.

An early implementation placed the optimization in `corpus.py`. The normal P2 replay correctly rejected that source drift. The failure is retained, and the unfinished full regression child was deliberately stopped with durable exit 15 before final rebinding; no campaign process was stopped. The optimized function was moved to the separate production module, the original corpus bytes were restored exactly, and the final P2 replay passes. The first process-visibility probe found no target under the sandbox and stopped without action; a scoped elevated inspection identified only the owned pytest child/tree before termination. Earlier binding drafts and targeted passes are preserved rather than overwritten. No old P2 contract was relaxed or rewritten.

Uncontended original/production/production/original verification produces identical result records and measures **1.831x engine-verification speedup**. Current header checks average 3.133s, versus the earlier 3.919s baseline. This header comparison includes a larger source inventory and different retained lane sizes; it is not a same-source campaign speedup. The earlier balanced-lane 1.659x execution gain and strict-comparison gain are not multiplied into these measurements.

## Fresh bounded path and remaining control costs

The fresh four-lane diagnostic takes 335.39s including prepare/host/assessment/audit: execution 178.42s and automatic assessment 67.52s. Peak sampled process-tree RSS is 2.80 GiB (250ms sampling, shared pages may be counted twice and brief peaks missed); retained case size is 570.4 MiB. Seed-dependent game lengths differ from P3AJ, so this is fresh path verification and throughput, not a controlled comparison to its trajectories. Fresh execution throughput is 21.52 games/minute. Every old/diagnostic constructor and policy seed, including unexecuted schedules, is excluded prospectively by the existing history inventory. No retry, replacement or pooling is used.

A retained full assessment replay completes in 64.84s with byte-identical samples and 22-cell statistics to automatic assessment. Delegating counters preserve real validation and show the following inclusive times; nested rows must not be added:

- engine_inclusive: 16 calls, 27.550s.
- header_inclusive: 16 calls, 50.968s.
- deep_attempt_audit_inclusive: 4 calls, 0.962s.
- sample_game: 64 calls, 0.470s.
- evaluate: 1 calls, 0.042s.

The warm metadata proxy performs 96 repeats of the same real one-attempt shallow audit in 0.473s. It is not a 96-shard journal, fresh outcomes or admission evidence. Scaling its per-record cost to the planned 18,240 prior-record checks across four lanes gives 89.8s sequential computational work; actual contention and record sizes can differ. Deep assessment and statistical replay are separately timed. There is no evidence that shallow prior-record checks dominate engine verification.

## Prospective long validation, still blocked

The review packet retains 6,144 games, balanced four lanes, sixteen-game shards, all 22 cells, 1,000-game and 100,000-boundary floors, full boundary comparisons and no retries/replacement/pooling. Actual full freeze currently rejects before creating output: `Current integration requires independent milestone review before a long campaign`. No host is prepared and no long schedule is sealed. `next-validation-preparation.json` binds the exact source digest, native build, gates, diagnostic and pending independent acceptance schema. It is an unaccepted review packet, not an acceptance record or certificate.

A deliberately labeled computational model scales the fresh execution phase by 96 (4.76h), separates the retained assessment's header time from scaled remaining work (23.1min), adds the warm metadata proxy and ten minutes of preparation allowance. It gives a central planning value of 5.33h. A rounded **5–9 hour planning range** adds engineering allowance for tails/contention. This is not a confidence interval, worst-case bound, guaranteed completion time or evidence that the eventual seeds pass gates. The assessment projection assumes its non-header work scales with games and that header/catalog growth stays small; it must be checked against the full frozen header before launch. Do not blindly multiply the entire small-run assessment by 96 or compound earlier speedups.

Estimated retained size at the observed mix is 53.5 GiB before extra artifacts and variation. Keep that capacity plus the plan's 64 GiB free reserve and concurrent-shard headroom. The RSS observation is not a guaranteed maximum. Use PokemonChampBot Python, no overlapping full suites/preservation scans and a plugged-in awake machine; the temporary host power request prevents idle sleep but not manual sleep or shutdown. This CPU Node/Rust/Python validator performs no neural inference, so GPU enablement does not directly accelerate it. No paid budget is inferred.

Before any actual long launch: obtain independent review/acceptance for these exact resulting sources, bind that separate record, refresh free-space/RAM assumptions, freeze genuinely new seeds excluding all historical schedules, inspect the full frozen control plane, and give the user a start/finish window and runtime range in advance. Do not promote this diagnostic, reuse a closed campaign or silently launch while review is pending. Diversity certification, training integration and held-out strength evaluation remain later gates.

## Verification and preservation

Final suites: **1,746 self-play + 83 adjacent = 1,829 Python tests**, 91 Rust tests, and P2 replay 240 transitions / 16 final states. The final 159 targeted tests are repetitions, not extra credit. Exact commands/environments/exits/logs, failed/aborted attempts, before/after profiles, prior basis copies and review packet are under `tmp/selfplay-p3ak-start-01`. The fresh execution and host evidence is `tmp/selfplay-p3ak-production-01/run-manifest.json`.

All 192 checked historical manifest files and 14,780 artifact receipts were audited. 5 old live-path receipts are explicitly stale after authorized edits; their exact original bytes are verified in preserved capsules. No frozen artifact or old manifest was rewritten. Both simulator inventories, all 133 historical accepted source files, the native build and 18 pinned P2 runtime files remain intact. Unrelated uncommitted work and starting handoff suffixes are preserved. Regulation remains the single switch in `config/regulation.py`; the new seed/tag are project defaults, not disclosed author choices.

Sealed release: `tmp/selfplay-p3ak-release-01/run-manifest.json`. Training admission zero; strength unmeasured; this is validation engineering, not performance replication.
