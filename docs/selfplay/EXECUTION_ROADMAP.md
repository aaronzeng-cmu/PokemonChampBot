# Historical self-play roadmap

Use the [current build plan](BUILD_PLAN.md) for the next experiment. The
directions below record decisions at the time each study was designed.

## Direction after P3BZ · 2026-11-19

Close the tested joint-targeting rule after the +2.78-point result (95% interval −6.58 to +13.04). Develop a candidate-conditioned joint-action value estimate for diverse legal attacks, switches and support choices on the three frozen P3BS actors. Collect paired training returns under plausible simultaneous opposing commands, check actor-only ranking on held-out training families and score one frozen chooser against the ordinary parent on fresh development contexts. Include a conditional independent-opponent test in the calibrated envelope. Preserve all 55 sealed final families and require separate approval for any logical run expected to exceed two hours. [P3BZ decision and proposed scope](P3BZ_JOINT_TARGETING_RESULT.md#next-bounded-comparison)

## Historical direction after P3BY · 2026-11-19

Close the tested team-preview selector after the +0.52-point fixed-turn result (95% interval −15.00 to +13.89). The next decision concerns exact double-target versus split-target choices, with a legal pair observed in 83 of 93 P3BY training episodes. Hold preview, moves and Mega choices fixed. Pair the root opposing commands and continuation randomness. Use terminal evidence to decide whether an actor-visible chooser merits scoring against the original policy on fresh development contexts. Preserve all three P3BS ancestries and the 55 sealed final families. Use an audited v3 budget and separate approval for any logical run forecast to exceed two hours. [Decision and proposed scope](P3BY_TEAM_PREVIEW_RESULT.md#next-bounded-comparison)

## Historical direction after P3BX · 2026-11-19

Close the tested Protect path before PPO and confirmation. Averaging plausible opposing commands lowered the label error estimate. The matched policy missed its conditional-choice and fixed-preview score gates. The next bounded milestone should isolate team-preview effects with all three accepted P3BS turn policies frozen. Compare actor-visible legal lead and roster alternatives with matched opponent preview and continuation RNG, then evaluate a frozen preview rule on development contexts. Measure full-path cost, use the audited v3 host and keep all 55 unexposed final families sealed. A larger run forecast to exceed two hours requires separate approval. [Decision and preview scope](P3BX_OPPONENT_COMMAND_RESULT.md#decision-and-next-bounded-comparison)

## Historical direction after P3BW

The terminal branch study and matched fit stop at the conditional-choice gate. Prioritize a bounded terminal-label and actor-calibration assignment with enough favorable and costly episodes, plausible opposing commands at the fork, and episode-disjoint validation. Keep the same end-to-end delivery cadence. Repeated PPO, fixed/free-preview development scoring and eventual simultaneous search follow evidence of a usable policy skill. [P3BW decision and evidence](P3BW_TACTICAL_POLICY_RESULT.md)

## Historical direction after P3BV

P3BV completed the bounded defensive pilot with a no-go for confirmation. Plan P3BW and subsequent work as longer, decision-sized milestones. Assign the diagnosis, implementation, tests, bounded experiments, recovery, evaluation and final decision together. Set internal stopping rules before execution and return one consolidated handoff when the evidence resolves the question or the agreed budget is exhausted. The next decision concerns tactical learning and full-game strength. [P3BW scope and proposed budget](P3BW_TACTICAL_POLICY_DEVELOPMENT_BRIEF.md) · [P3BV evidence](P3BV_DEFENSIVE_PPO_PILOT.md)

## Historical self-play milestone handoff — 2026-11-18

The current self-play state and next-agent instructions are consolidated in [the P3BU milestone handoff](C:/Projects/Fun/PokemonChampBot/docs/selfplay/milestones/2026-11-18-p3bu/README.md). P3BU repair/review is already complete; P3BT remains failed with provisional scientific evidence; P3BS is the latest accepted useful-learning result. Native3/reference32, competitive strength unmeasured. No new campaign authorization. Read this milestone before any older self-play running/launch/preparation entries. Other project work and historical records below remain preserved.

## Current combined delivery — 2026-10-28T18:40:29.004809-04:00

P3BP completes tactical supervision,mixed opponents,matched controls and typed public facts with actual learning/recovery/audit.337 tests and5120 executions pass. See P3BP_TACTICAL_LEARNING.md and P3BP_RUN_MANIFESTS.md.
Next major decision is the reviewed47424-execution comparison (estimate8-11h),not another larger unchanged three-team run. Native3/reference32 unchanged. After confirmatory learning evidence,consider a latency-matched search ablation;do not claim competitive strength from development diagnostics.

# Self-play execution roadmap: larger, outcome-based milestones

Updated 2026-10-25 at the user's request to make substantially larger progress per delivery. This is the current execution order; historical P3 plans remain evidence of their original scope. Read alongside `P3BH_REVIEW.md` and the original replication implementation plan.

## Operating rule for every subsequent milestone

Deliver a working vertical slice: implementation, relevant tests, actual bounded execution, recovery, evaluation, artifact audit and one consolidated report. Preparation, a benchmark, a source freeze, a timing repair or resealing alone is not a planned milestone. Resolve routine failures and repeat affected checks within the same work package; preserve failed evidence and do not silently replace scheduled samples. Escalate a genuine correctness failure, a material scope change or an exhausted agreed compute budget, rather than stopping after each successful substep.

Use one review at each consequential boundary: a new runtime domain/admission scope, a changed learning contract, or a larger compute budget. Existing accepted mechanics need targeted regression checks when reused; do not repeat an entire long mechanics campaign for documentation changes or an unchanged learner integration. Keep source and artifact provenance, but automate its creation and verification as part of execution. No automatic approval of new teams or long runs is implied by this roadmap.

## 1. Complete the learner end to end (next delivery)

Execute the exact reviewed P3BH pilot as one package, using the independent acceptance and canonical output documented in `P3BH_REVIEW.md`:

- Two rounds of 72 complete training games, from scratch, on the three admitted teams. Record actual PPO steps, finite losses/gradients, KL, entropy, value error, reward counts, actor decisions and policy hashes.
- Recover the live second-round checkpoint in a fresh process with nonempty AdamW state. Compare final model, optimizer, global/per-player RNG, game hashes and update metrics exactly. Its 72 replayed games receive no new training credit.
- Run all 144 scheduled native/reference evaluation executions against uniform and frozen-initial policies. Preserve all team-pair, mode and learner-side strata. Report wins/losses/draws; label these tiny results a functional evaluation.
- Audit every stored trajectory and checkpoint, recompute counts and behavior/GAE checks from the appropriate pre-update model, verify durable parent/child exits and the final source guard, and seal one completion report. Validate the evaluation and recovery artifacts, not only a summary `passed` flag.
- Use a process-tree wall guard and power hold, record wall/CPU/RSS separately, and retain progress and failure receipts. The frozen pilot has a 900-second operation budget; the outer process guard must also cover uninterruptible updates, startup and descendants. Declare the total bounded window before starting.

The next handoff should contain an executed learner and its verdict, not another pilot-preparation package. Do not add another review between the accepted pilot's collection, updates, recovery, evaluation and audit. Do not rerun the canonical pilot after a partial failure; diagnose it and make any necessary replacement explicit.

Success means the complete PPO path works. Four possible optimizer steps and 36 unique evaluation contexts per baseline do not demonstrate competitive learning. On failure, repair the actual failure within a consolidated fix/validation package; avoid unrelated architectural work.

## 2. Demonstrate reproducible learning and expand diversity in one development package

Build the next experiment controller and team-expansion path together, with a single integrated review before a larger training launch. Keep the existing exact-three-team executable immutable and version the new scope.

Suggested first learning budget: three independent training seeds, 4,096 complete training games per seed, fixed checkpoints and an explicit wall/CPU/GPU/storage cap. Treat these numbers as a planning proposal, not authority granted by the 144-game acceptance. Calibrate total end-to-end cost from milestone 1; select and freeze the final budget once, then execute all seeds, recovery checks and evaluation under that scope.

Required learning work:

- Replace the current two-round hardcoded schedule with a bounded configurable experiment runner. Record rollout size, effective optimizer batch, microbatch, epochs, total optimizer steps and sample reuse. Accumulating every microbatch into one full-rollout step is the present behavior; merely increasing game count does not increase update frequency proportionally. Specify and test any change to that learning contract.
- Add a small frozen opponent population with recorded sampling weights and policy versions, initially uniform, initial policy and prior checkpoints. Do not begin by implementing a large league framework. Compare latest-policy-only self-play and the simple population under comparable game/update budgets if population sampling is introduced.
- Evaluate final and prespecified checkpoints on seeds excluded from training. Use at least 512 unique contexts per baseline per training seed for the primary restricted-domain estimate; explicitly stratify by mode, team pairing and side. Reusing a context across baselines is pairing, not additional independent evidence. Bootstrap/aggregate at the independent game context and training-seed levels, not at action/boundary level.
- Predeclare a primary comparison (for example final policy versus frozen initial), minimum useful effect, uncertainty method and checkpoint-selection rule. Use a separate final holdout after tuning. A reproducible positive improvement is a learning result; failure or an inconclusive interval is also a valid milestone outcome and should trigger a targeted diagnosis, not a larger blind run.
- Include a small learned-policy native/reference comparison and exact checkpoint recovery per seed. Do not double every large evaluation through both backends once the comparison sample passes; use the trusted backend for the broader evaluation and retain clear backend accounting.

Required diversity work, developed alongside the experiment runner:

- Rank the remaining corpus by **new families and shared missing mechanics**, then select a cohort of roughly 24–64 teams spanning at least 8–16 families if the corpus and implementation cost support it. Freeze training/validation/test splits by family before optimization. Report actual yield and rejected requirements; these are engineering targets, not permission to bypass admission.
- Implement shared missing mechanics in batches and validate their interactions as one domain extension. Produce a cohort-level capability/adapter/admission proposal, rather than repeating the full project sequence for each individual team.
- If broad native support remains the critical path, evaluate a separately reviewed **reference-backend training route** using already valid corpus teams. Require the same actor-only information, action, reward, completeness and learner contracts; never make the existing native certificate claim reference-only teams. A slower reference route can establish diverse learning while native coverage grows. Measure actual throughput and choose based on time to a trustworthy learning result.
- Record source and confidence for assumed stat spreads; keep plausible reconstructed spreads distinct from author-confirmed sets. Deduplicate families and prevent split leakage. New sourcing is useful only if it yields valid, diverse teams that the selected training backend can execute.

The delivery should include the controller, evaluation harness, an executable cohort route, measured end-to-end cost and one exact larger-run proposal. If the current admitted three-team experiment can proceed first, do not block that useful learning measurement on completion of all native mechanics. Any result on three teams remains restricted-domain evidence.

## 3. Produce a credible strength result

After the pipeline learns reliably, run a diverse-team experiment against fixed stronger opponents, with family holdouts and multiple training seeds. Increase model capacity, static move/species features, opponent population complexity or training budget only in measured ablations that identify the bottleneck. The current 509,602-parameter smoke model and three-team domain are not the author's full system.

Bundle policy-only evaluation, search integration and a matched search ablation into a complete strength milestone. Compare the same checkpoint, opponents, team distributions and seeds with and without search at a fixed latency budget. Include the existing project bot or another reproducible stronger baseline, rather than relying only on uniform and initial policies. Keep policy-only strength separately measurable.

Declare success using the original replication plan's engineering, strong-internal and external-performance labels. Internal improvement or synthetic task success does not establish ladder strength. External ladder activity, paid compute or deployment remains a separate scope decision.

## Speed work that changes time to the next result

Measure complete episodes and actor decisions per second, optimizer samples per second, and total wall time from process start through audited final artifacts. Separate collection, actor encoding/copying, inference, updates, checkpoint I/O, reference comparison and audit. Report peak sampled process-tree RSS and GPU allocated/reserved memory. Never present the isolated 5.39x CUDA gradient result as a full-pipeline gain.

Prioritize persistent workers, actual inference batching across active games, fewer redundant JSON conversions/state exports, and efficient rollout packing if the profile supports them. Keep strict validation at trust boundaries; avoid paying the same source verification cost in every environment step. After parity is established, keep detailed differential diagnostics on a fixed sample and lightweight production trajectory data elsewhere, with sufficient data to reproduce returns and updates. Compare fixed workloads before integrating changes.

Stop pursuing micro-optimizations that do not materially reduce whole-milestone time. No speed gain should require a separate reporting-only milestone. Run relevant tests once per final candidate, broaden only when changes or failures justify it, and reserve expensive all-domain validation for actual domain changes.
