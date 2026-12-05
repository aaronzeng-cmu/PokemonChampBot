# P3ak independent review — accepted for fresh validation preparation

2026-10-18. **No new actionable finding. The P3AJ source-binding finding is resolved, and I accept the current production integration for fresh validation.** This accepts the exact reviewed implementation and diagnostic evidence; it does not certify a long campaign, admit teams for training or measure playing strength. No long campaign was frozen or launched during this review.

## Scope and verification

The v2 basis binds 168 files, with source digest `adeb2f325b4a9c57196a0c4f1c7d1e36cdd48a5f0cd18b38f396156a92bced99` and native build `cffcb217cd16c2f01ec53bb4fc30e292ab5cd401234ca1d9773fe9e3968028ab`. The basis at review is SHA-256 `cba797f1dc80338208ebfa371ae2a41fce8a75686229b8924cbfc62310fd45db`.

The inventory now includes all four reported omissions. Its static import traversal covers function-local imports, relative imports and package initializers while retaining the explicit Node/Rust/JSON/exec inputs. Lookup reuse lasts only for one walk. Drift tests reject all four reported dependencies through basis/readiness/preflight/freeze/header/run/assessment. All 66 project-local Python modules observed during this independent audit were present in the bound inventory. This supports the current concrete dependency set; it is not a proof about arbitrary future dynamic imports.

Independent checks passed:

- **148 targeted Python tests**, covering source drift, production integration, Windows host behavior, execution, statistical dependencies and strict comparison. These include the new membership/content/containment and fresh-inventory tests.
- Reverified the P3ak release, diagnostic, retained assessment replay, real host/assessment and all four shard results. The production validator confirms **64 complete games / 1,620 normal and restored boundaries**, complete required counters and matching recorded per-game trajectories.
- Recomputed all 22 statistics from the retained samples; they match both assessments exactly. The small diagnostic is correctly rejected for floors, diagnostic status and insufficient coverage/precision. No distribution rejection occurred, but that does not establish adequate statistical power.
- The original and optimized engine validators returned identical records for the real **1,322-file** engine. The original P2 validator remains unchanged. The sealed prior full-suite/P2 results were inspected as retained evidence; this review does not claim to have rerun all 1,829 Python tests, Rust tests or P2 replay.

The optimized verifier still discovers and hashes every current file on each call, enforces exact membership/content and uses resolved containment from the shared inventory producer. It removes a second content-hashing pass without introducing a persistent cache or a timestamp-based shortcut. I found no reason to block this implementation on another optimization milestone.

## Acceptance record and activation

The separate record is `tmp/p3ak-independent-review-01/acceptance/run-manifest.json`, schema `independent-production-integration-acceptance-v1`. It binds the exact current source digest, repaired DLL, unchanged gates, this report, test/audit evidence and preserved source copies. It leaves training admission and complete-campaign certification false.

The production basis has **not** been edited by this review. The next agent can preserve its present bytes, add this record as `inputs.integration_review`, set `integration_review_accepted=true`, and recompute its envelope. Keep the 168 source bindings, build and requirements unchanged. The acceptance is specific to those bytes: a later runtime/test/configuration source change requires a new source digest and corresponding review.

Some milestone tests intentionally assert the current pending-review state. After activation, distinguish those phase-specific assertions from source/mechanics regression failures; do not modify frozen sources merely to make an old phase assertion green. If making those tests phase-independent, update their bindings and acceptance together before freezing.

## Next step: final preparation, then long validation

1. Bind the acceptance record and confirm readiness now permits long freeze with the same current sources and build.
2. Freeze a genuinely new 6,144-game schedule, balanced across four lanes in sixteen-game shards. Exclude all historical constructor/policy seeds, including unexecuted schedules and diagnostics. Preserve the old campaigns and their verdicts.
3. Inspect the actual full freeze and all lane headers before any execution. Confirm 384 total shards, 96 per lane, full schedule/seed coverage, one attempt, unchanged source/statistical/comparison gates and adequate resources. Measure the full-size header/catalog cost and update the estimate if it differs materially from the model.
4. Before launch, state the start/finish window and runtime range, CPU/GPU implications, resource contention and awake-machine requirements. The current **5–9 hour range is a reasonable provisional engineering allowance**, not a measured full-run bound or guaranteed finish. No start time or finish window is assigned by this review.

The central 5.33-hour model separates execution, assessment and shallow prefix overhead; it avoids multiplying nested timings or compounding unrelated speedups. Its assessment non-header scaling and full-header assumptions remain operational checks. The 1.83× engine-verification improvement is supported by the retained paired measurements; the header comparison uses a changed inventory/lane shape and is not a controlled whole-campaign speedup.

Budget storage for approximately 53.5 GiB of results **plus** the 64 GiB free reserve and additional headroom; refresh available disk and RAM before launch. The observed 2.80 GiB RSS is not a guaranteed maximum. Keep full suites/preservation scans out of the timed campaign. The host prevents automatic idle sleep, not manual sleep or shutdown. CUDA does not directly accelerate this CPU validator, and no paid compute is implied.

There is no need to repeat another broad development cycle before these final checks. Once the frozen campaign completes, its full-game/boundary floors, all 22 cells, execution history and every source/state/actor/journal/chance/restored comparison still determine admission readiness. Training diversity, collection/training integration and held-out playing-strength evaluation remain subsequent work.

Independent evidence is under `tmp/p3ak-independent-review-01`: `tests.xml`, `review.json`, the acceptance record and the sealed review manifest. Production sources and historical evidence were not changed.
