# P3BT shutdown failure review — 2026-11-03

**The failed shutdown verdict is correct and must remain intact.** Worker exit 0 and a passing automatic audit do not satisfy the frozen clean-process-tree gate. No restart, retry, original finalization or successful campaign release is justified by those two facts.

**The saved computation is intact at the artifact level.** This review verified exact membership and every hash in the result's **42,026 files**, the automatic audit artifacts, the failure release, all **405** source bindings and preservation of the **388** P3BS source bindings. All six cold-recovery receipts match their saved model/optimizer/RNG targets, learning receipts and game hashes. This supports a separately reviewed archival assessment rather than automatically discarding the computation or rerunning seven hours of training. It does not retrospectively pass the shutdown gate or independently re-establish all game semantics and learning statistics.

Failure release SHA256: `83882cc60888c5c8fb202e42369840957dba723fbcfc91d36761fa6a379753ea`. Review evidence: `tmp/p3bt-shutdown-review-01/audit-result.json`; sealed review: `tmp/p3bt-shutdown-review-01/review/run-manifest.json`.

## Findings

### P1 — Unknown owned-process status can incorrectly pass shutdown

In `src/doubles/selfplay/diverse_host.py:47`, `living()` catches every `psutil.Error` and treats the process as absent. That includes inspection failures such as `AccessDenied`, not only a confirmed exit. An owned process can therefore become uninspectable, disappear from `survivors`, and produce `normal_completion=true` after worker exit 0.

The isolated simulated-process control reproduces that false success on the actual frozen host implementation. This is a latent defect, not an explanation for P3BT's observed failure: P3BT did detect the survivor and rejected completion. A repair must distinguish confirmed exit/birth replacement from unknown status, record inspection failures and prevent unknown cleanup state from being certified as clean.

### P2 — A known orphan can drop out of resource accounting

At `src/doubles/selfplay/diverse_host.py:62`, the active sample is rebuilt from the main worker's current descendants. Previously discovered identities in `owned` are consulted only if the tree query raises. A process that remains alive after becoming orphaned can disappear from current descendant enumeration without an exception; its memory and advancing CPU are then omitted until the final ownership check.

The simulated control records a child once, removes it from the enumerated tree while it remains alive and grows beyond the RSS cap, then observes a second sample containing only the parent. The host records no resource violation. Continue sampling the union of newly discovered descendants and all previously owned, birth-verified live processes; handle inaccessible counters explicitly. Do not infer harmlessness from the survivor's very small historical CPU/RSS sample.

### P2 — The process record cannot identify the shutdown blocker

The process record at `src/doubles/selfplay/diverse_host.py:68` retains PID, birth, maximum sampled CPU and peak RSS, but no executable, command, parent identity, first/last observation or exit evidence. It cannot establish whether PID 35004 was a simulator, recovery-related helper, runtime service, console helper or something else. Low resource use does not establish that it was harmless. Its role and the underlying leak remain **unresolved**.

Record executable identity, parent PID and birth where available, launch/observation times, relevant command or script identity, per-process lifecycle/status and inspection errors. Capture the ownership chain while processes are alive. At cleanup, retain the exact identity and distinguish termination requested from termination confirmed. The separately preserved Windows inspection found no matching live owned births after P3BT cleanup; the host's own receipt does not provide that confirmation.

## What the historical evidence establishes

- The host's worker exit is integer 0, but `normal_completion=false`, with both `surviving_descendants_before_cleanup` and `owned_cleanup_pids` equal to `[35004]`. Outer and launch-CLI exits are integer 1. No timeout or recorded resource-limit violation occurred; all enclosing power holds were released.
- Recorded process identity: PID **35004**, birth **1793684062.8675313**. It was born **730.83 seconds after the execution host started**, **9.003 seconds before** the first cold-recovery worker's birth. It is not that recorded recovery worker, and it was not created during finalization. This localizes investigation to early execution; it does not identify a causal operation.
- The host recorded CPU **0.015625 seconds** and peak RSS **14,557,184 bytes** for this identity. These are sampled observations, not a complete activity or safety proof.
- The sealed failure report records an outside-sandbox inspection of 87 owned births with no matching live processes or uncertain queries after cleanup. This review verified the preservation record; it did not repeat that live Windows inspection or target any current process with a reused PID.
- The stored result and automatic audit still match their seals after shutdown. The audit reports **40,512 post-launch nominal executions**, **288 PPO boundary audits** and **three exact teacher replays**. The six successful cold-recovery receipts match their saved expected targets. The separate 384 teacher-state games and additional correction verification are not silently added to an asserted complete physical total.
- Host/outer success releases, original completion reservation/output and final release remain absent. The canonical claim remains consumed. Sources and all five bound production scripts remain unchanged.

## Independent review scope

The evidence check completed normally in approximately **92 seconds**, with no owned cleanup or surviving descendants. Four final simulated-process checks passed: clean completion, rejection of an actual survivor despite worker exit 0, reproduction of the uninspectable-process false pass, and reproduction of omitted orphan resource use. These tests intentionally assert the current defects; implementation regression tests should require the repaired behavior.

No new battle, optimizer update, campaign launch or finalizer ran. This was an integrity/lifecycle review, not a repeated full behavior audit or statistical verdict review. The original automatic audit remains historical evidence. A first review-harness attempt assumed the helper bindings were a list; they are a mapping. That review-only error and its exit were preserved, the reader was corrected, and the successful attempt used a new capture directory. Frozen production sources were not changed.

The targeted historical Windows process-creation lookup could not run: automatic approval review failed because its review model was at capacity. This was not a determination that the lookup was unsafe. The initial sandbox event-log inventory was also inaccessible. No process identity is inferred from unavailable logs.

## Consolidated next step

Prepare one **shutdown repair and archival assessment package**, rather than another long campaign first:

1. Preserve the failed campaign, claim, original gate and final-family exposure ledger. Keep this review and future assessment outputs separate from every closed artifact.
2. Implement the host repairs under a new reviewed source basis: explicit process lifetime ownership and helper closure, complete birth-aware resource tracking, recorded unknown inspection states, diagnostic metadata and confirmed post-cleanup state. Forced cleanup must remain distinguishable from normal completion.
3. Exercise real Windows lifecycle tests with an ordinary child, a deliberately orphaned descendant, delayed/helper exit, worker failure, PID/birth mismatch and inspection failure. Include a short representative CUDA/checkpoint/recovery lifecycle with process identities recorded from launch through quiescence. Use the early-execution timing above to guide investigation. Passing a generic sleep-process test alone does not establish that the original leak is fixed.
4. Specify a separate archival policy for these immutable completed outputs. It must retain `clean_shutdown_pass=false`, the forced-termination record and the unresolved identity, and clearly separate artifact/scientific acceptance from operational success. Verify raw outcomes, statistical endpoints, correction accounting and the learning-audit lineage under that policy before accepting a learning result. If the required integrity or resource assurance cannot be established, retain the outcome as provisional; do not silently waive it.
5. Review that complete package once. Decide from the resulting scientific evidence whether any fresh training is worthwhile. Any new campaign needs a new canonical identity, updated exposure exclusions, measured budget and separate launch grant. The original P3BT finalizer must not be used to retrofit a successful host receipt.

Admission remains **3 native / 32 reference teams**. No policy promotion or new competence/competitive-strength claim is made by this review.
