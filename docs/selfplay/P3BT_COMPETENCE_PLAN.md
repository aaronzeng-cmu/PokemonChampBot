# P3BT proposed competence experiment

Prepared 2026-10-31 from the completed P3BS evidence. This is an implementation handoff and proposed experiment, not a launch grant or admission change. Keep P3BS sources, policies, claims and results immutable.

## Decision

Use the three P3BS typed-teacher-mixed final checkpoints as the next candidate ancestors. The combined method reached 44.66% against the original heuristic and 39.97% against its variant; the other P3BS trained arms remained around 15–18% against the original heuristic. Preserve those unsuccessful arms as evidence and frozen comparisons. Do not spend another full campaign retraining all three.

The next substantial deliverable should be one integrated competence experiment: training-state diagnosis, an improved typed learner, stronger opponent coverage, a complete acceptance package, and a single fixed-budget run after launch approval. Avoid separate review milestones for each routine helper, fixture or report.

## Resolve the learning attribution gap cheaply

P3BS tested a combined typed representation, teacher warm-start and PPO pipeline against a frozen parent. It did not measure a typed warm-only policy against the same final opponents, so the result does not establish how much battle strength PPO added after imitation. Likewise, representation, residual capacity and teacher compatibility are bundled in the successful arm.

Before freezing a new long run, use the existing training/development splits to compare each seed's saved P3BS pre-fit, post-fit and final checkpoints against the same opponents and contexts. The post-fit checkpoints already exist; no refitting is needed for this diagnosis. Inspect teacher agreement and policy/value errors on training/development actors. Preserve all outcomes and choose the candidate configuration using those splits only. These are bounded components of one package, not another campaign.

If post-fit play already explains most of the improvement, prioritize demonstrated PPO value over merely adding more PPO steps. If PPO adds a consistent development gain, continue that method with a harder opponent distribution. Never choose a seed or checkpoint using P3BS final-family performance.

## Two live arms, with frozen comparison policies

Use three ancestry-matched seeds and the same typed architecture for both live arms:

1. **Continuation control:** resume each corresponding P3BS final typed policy and its optimizer under the current collection/update law for a fixed additional budget.
2. **Competence candidate:** start from the same ancestors, refresh teacher supervision on newly collected training-family states and train against a prespecified stronger opponent mixture. Use the same primary battle budget and PPO update count as the continuation control.

The candidate is an explicitly combined intervention. Its contrast estimates the effect of that package; it does not separately identify the contribution of each change. Retain the candidate's post-supervision/pre-PPO checkpoint as a frozen warm-only comparison. Also retain all three original P3BS final policies as frozen predecessors. Neither comparison needs a live training arm.

Build the refreshed labels only from training-family actor views collected under the typed policies. Reuse the actor-only teacher and approved public Dex inputs. Bind actor source, family, information mode, teacher version and episode-level training/validation partition. Do not acquire labels from development or final trajectories. Count teacher-state collection explicitly in the budget, even if it reuses a scheduled training rollout; do not count replayed or relabeled data as additional independent battle evidence.

Keep supervision's optimizer separate from inherited PPO moments and bind the resulting policy versions before collecting new on-policy PPO samples. The post-fit model must generate the values/probabilities used in objective audits, as repaired in P3BS. Do not use pre-fit behavior probabilities to credit post-fit PPO.

Use the bounded development comparison to freeze the candidate opponent mixture. It should include the original heuristic and the stronger typed policy population, rather than allocate the entire neural portion to the much weaker old predecessors. If the previously evaluation-only variant becomes a training opponent, mark that change explicitly and replace its role as an unseen-strategy challenge with another fixed actor-only opponent. Maintain CTS/OTS and learner-side balance. Keep inference laws identical across paired comparisons.

Do not add another architecture or native-admission expansion to this experiment unless the bounded diagnosis identifies a concrete blocker. The existing 32-team reference path is sufficient to test the learning change. Native widening remains separate from the strength verdict.

## Freeze evaluation once

- Add all 16 P3BS final families to exposure history. They remain useful as a historical benchmark, but are no longer untouched confirmation data.
- Select a fresh final cohort using metadata alone, before new policy scores are inspected. Keep all current training/development and prior exposure exclusions.
- Evaluate the candidate, continuation control, frozen P3BS predecessor and candidate warm-only policy with matched contexts, sides, information modes and opponent seeds. Count the shared frozen comparisons once in the budget.
- Keep one declared primary endpoint. Recommended primary: absolute score against the original heuristic, with the lower bound of the prespecified clustered 95% interval above 50%. Also report the paired change from the frozen P3BS predecessor. Freeze this choice and any minimum useful-gain requirement before launch; do not change it after seeing results.
- Treat challenger performance, warm-only-versus-PPO gain, neural non-regression and CTS/OTS differences as declared secondary checks. A successful narrow primary does not establish broad competitive strength. If multiple opponents must pass for the overall competence claim, specify that joint rule before launch.
- Retain seed and crossed-family dependence in inference. Three ancestries remain a limitation. If uncertainty dominates, allocate additional budget to independent ancestries/families based on development planning rather than only repeating contexts within the same clusters.
- Run the final evaluation once at the fixed endpoint. No post-result extension, replacement of failed games, favorable seed selection or repeated testing until a threshold is crossed.

## Faster execution without weaker evidence

P3BS recorded 905.67 seconds of primary PPO optimizer work, about 15.09 minutes. This excludes teacher fits and passive replay, but shows why a faster gradient kernel alone cannot remove most of the 7.98-hour main command. Producer evaluation collection/serialization/behavior checks accounted for about 7,722 seconds; production result creation took 19,920.52 seconds before the remaining main-command audit/orchestration time.

With P3BS's unchanged per-arm quotas, reducing four live arms to two changes nominal work from 47,424 to 26,304 executions, a **44.5% workload reduction**. This is only a comparison of counts: the proposed frozen warm-only evaluations, teacher-state collection, larger training budgets or changed opponents must be added explicitly. It is not a promised wall-time reduction.

Use that saved allocation deliberately: either finish sooner, or give the two relevant arms more training and stronger evaluation within a measured cap. Do not automatically multiply the old runtime by the execution-count ratio. Typed policies, opponent choices, battle length and correction frequency change costs.

A useful planning candidate is **3,072 additional primary games per seed per live arm**, twice the previous per-arm budget. Across two arms and three ancestries this retains P3BS's 18,432 total primary games; keeping its other per-arm quotas yields 35,520 nominal executions before new warm-only evaluations or teacher-state collection. That concentrates the previous training allocation on the viable representation while leaving roughly 11,900 executions of the old nominal budget available for those additions or a shorter run. Freeze the actual allocation after the bounded diagnosis and measurement; these arithmetic counts are not launch authority.

Measure the new representative pipeline once and report collection, serialization, behavior/objective auditing, optimization, checkpointing and source verification separately. Investigate repeated actor decoding and immutable source hashing only if profiling shows meaningful cost; preserve raw game hashes, exact checkpoint lineage and mandatory correction replay. Avoid another speculative comparator rewrite or concurrency increase without a measured benefit.

## Complete acceptance package

Deliver together: new canonical run/proposal, exact parents and optimizer migration, teacher lineage, exposure ledger and schedule, corrected-request/held-choice controls, post-fit learner GAE coverage, representative original/cached controls, cold recovery, actual model/update audits, resource forecast and explicit statistical endpoints. Use the existing full diagnostic path where applicable; adapt only the parts required by the new parent and supervision contracts. Preserve negative and inconclusive outcomes.

Finish implementation and bounded validation before seeking the final exact-run launch grant. A single review should cover the whole ready package. No long run, admission change or checkpoint deployment is authorized by this plan.
