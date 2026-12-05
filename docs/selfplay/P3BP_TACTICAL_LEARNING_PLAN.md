# Next milestone: tactical competence against stronger opponents

2026-10-28. Forward plan after the P3BO diverse campaign. This document does not change the closed experiment, its useful-gain threshold, admission or compute authority. Keep the P3BN plan and P3BO evidence as historical records.

## Deliver an improvement experiment, not another infrastructure milestone

Build and evaluate one complete tactical-learning package: a reproducible development diagnosis, actor-only teacher/data path, stronger training opponents, matched learning treatments, recovery, held-out evaluation and artifact audit. Bundle relevant efficiency work into that delivery. Do not deliver a sequence of preparation-only phases, individual-team admissions, source freezes or reseals.

P3BO increased scores against old neural policies but left the heuristic score near 10% on final families. The final policies also score only 14.97% against that heuristic on training families. The issue therefore exists within the training domain as well as on unseen families. Training used only the current neural policy as opponent. Neither the heuristic nor the frozen ensemble supplied training opponents; their evaluations cannot by themselves teach the learner to beat them.

The smoke encoder supplies move/species identity embeddings, numerical battle information and serialized public context, but no dedicated typed static Dex feature vector for move power/type/category/accuracy or species base stats/type. The heuristic accesses such static facts explicitly. That is a plausible sample-efficiency bottleneck, not proof of the cause of individual losses. An untrained larger network or a longer identical self-play run should not be the default response.

Keep native admission at three teams and reference training at the existing exact 32 teams for this milestone. Broadening mechanics or collecting hundreds more teams is not a prerequisite to beating this existing, reproducible baseline.

## Establish tactical failure evidence on training/development data

Use saved training/development trajectories and frozen P3BO policies. Preserve the final-family results as the original outcome; do not use individual final losses for tactic selection or hyperparameter tuning.

Record action distributions separately for preview, normal move, pivot and replacement. Distinguish optional from forced switching, status/support moves from damage, and legal ally support from accidental friendly fire. Inspect targeted examples of immunity avoidance, move/target selection, obvious knockouts, defensive switching, speed control, protection and preview coverage. Report behavior probabilities and alternative legal candidates where practical. Disagreement with the heuristic is a diagnostic, not an error label; the heuristic is not an optimal policy or damage oracle.

Include a bounded comparison of the existing stochastic policy and a fixed deterministic legal-action choice rule. It must be reported as an evaluation-policy ablation, not selected on the final holdout or substituted silently for the P3BO stochastic endpoint. This separates diffuse action probabilities from failure to rank useful actions.

Construct a compact tactical test suite with unambiguous, actor-visible situations and held-out variations. For example, compare an immune attack with a clearly effective legal alternative, distinguish ally-targeting damage from foe targets, and select a forced replacement without reading opponent secrets. Mask states whose best action depends on unknown speed, set or hidden rollout information. Version the suite and keep diagnostic success separate from battle win rates.

## Implement a teacher and mixed-opponent training path

The frozen P3BO heuristic remains the evaluation baseline. Do not improve it in place and retain its old name/hash. If teacher logic needs repairs or richer scoring, introduce a separately versioned teacher and preserve the original opponent for comparison.

Generate teacher labels only from approved training-family actor views. Reuse existing saved training states and add bounded learner-versus-teacher collection on those families where necessary. Store provenance, policy version, legal action set and original/canonical action mapping. Avoid relying solely on teacher-versus-teacher states: include learner-reachable states, where recovery from poor decisions matters. Deduplicate states and split offline teacher data by episode/context rather than adjacent actions from one battle.

Train on the existing complete legal joint-action and ordered-preview distributions. Prefer tied or soft teacher targets where several actions have comparable scores; do not teach arbitrary raw roster-order tie breaks as strategic truth. Map targets through the same reversible coordinates used by the policy. Test target normalization, legal masking, both player roles, roster/slot permutations, and CTS/OTS information boundaries.

Supervised teacher loss must be a separately recorded objective. Teacher actions are not on-policy PPO samples: never attach the learner's old log probabilities to teacher actions and pass them through the PPO ratio. Preserve PPO's actual behavior-policy probabilities, learner-only loss, complete-game returns and role-specific RNG. Avoid copying opponent value estimates or hidden simulator state into the actor.

Extend the existing population/collector under a new versioned training contract to sample a frozen mixture of current-policy self-play, the actor-only heuristic/teacher and frozen P3BO opponents. A reasonable calibration starting mixture is 50% current, 25% heuristic, 25% frozen neural ensemble, sampled independently of family/mode/side. Select final weights on training/development data and freeze them before the confirmatory run. This is a starting design, not a claim of optimal weights or the author's settings.

## Use one matched experiment with interpretable treatments

Preserve each P3BO seed's final checkpoint as the continuation parent and fixed evaluation predecessor. Prefer a consolidated three-treatment comparison if calibration fits the agreed budget:

1. Current-policy-only PPO continuation, as the control for spending more compute.
2. Mixed-opponent PPO with the same representation and initialization, to test opponent exposure.
3. Teacher warm-start followed by the same mixed-opponent PPO, to test whether tactical supervision adds value.

Use the same three ancestries, family exposures, continuation-game and PPO-update budgets across arms. Keep fresh non-overlapping battle RNG streams where trajectories are not intended to be paired. Pair the evaluation contexts. Report extra teacher-collection games, supervised samples, optimizer steps and wall cost separately; do not describe the teacher arm as compute-matched unless the additional cost is actually matched.

Retain the inherited model representation initially. If the existing model cannot fit held-out tactical/teacher tasks under a bounded diagnostic, add typed static Dex features as a clearly named representation treatment. Static facts such as move type/power/accuracy/category/targeting and species types/base stats are allowed knowledge; actual opponent items, abilities, spreads and unrevealed moves must remain masked according to the actor view. Known public changes, such as altered types/forms, require correct handling. Document checkpoint migration and distinguish transferred tensors from newly initialized layers. Do not change architecture, reward shaping, optimizer frequency and opponent mix all at once without an ablation.

A proposed starting scale is three ancestries × three treatments × 2,048 complete continuation games, with 64-game rollouts and two PPO steps per rollout. That is 18,432 primary games and at most 576 new PPO steps, before supervised work, recovery and evaluation. This is an estimate for calibration, not an approved budget or a guarantee of sufficient learning. Reduce to a predeclared control-versus-combined comparison if the calibrated all-in cost is excessive, and disclose that it cannot isolate the separate teacher/opponent contributions. Do not run a succession of ad hoc long experiments while changing the question.

## Freeze the success criterion and fresh evaluation

Keep the original heuristic and all frozen P3BO predecessors as named evaluation opponents. Include an independently specified second competent opponent or tactic variant, frozen before final evaluation, if one can be implemented faithfully. This checks narrow exploitation of the teacher without requiring a large league or external services.

The primary learning question should now concern the fixed heuristic or a fixed competent-opponent suite, rather than only an old neural predecessor. For example, predeclare a useful improvement threshold of ten percentage points against the heuristic relative to each frozen P3BO parent, with a confidence interval on the paired increment. Separately report whether absolute score reaches 50%: a move from 10% to 25% is useful learning but still loses most games. Keep a prespecified non-regression comparison against the neural ensemble and report mode-specific results. Freeze all thresholds before launch; do not relax P3BO's five-point threshold retrospectively.

If comparing multiple confirmatory treatments, predeclare the primary contrast or adjust multiplicity. Use paired context outcomes and account for training ancestry and both families in each matchup. Three ancestries give limited seed uncertainty regardless of the number of actions. Report per-seed and per-family results, absolute scores and win/draw/loss counts.

P3BO's final-family benchmark has now been reported. Keep it as a frozen regression benchmark, not an endlessly reusable source of tuning feedback. For a fresh confirmatory unseen-family claim, select a new metadata-only set from untouched final-split families, disjoint from all families used for training, development or prior final-result-driven choices. Use an evaluation-only adapter and never admit these teams to training. If the existing final families are reused, label the result a repeated benchmark explicitly. New RNG seeds alone do not create new held-out families.

## Make implementation and execution faster together

P3BO's evaluation timers total approximately 88 minutes, and recorded training components total 117 minutes, with additional audit/source/startup cost. Optimizer work was 577 seconds, only 3.16% of captured wall. Faster gradients alone cannot materially change a five-hour experiment. Do not present the reduction from P3BM's 7h49m to P3BO's 5h05m as a matched speedup: counts, opponents, backend, lengths and auditing workload differ.

Measure complete audited execution for the actual new workload. Prioritize reusable typed actor representations, repeated packing/canonicalization, serialization and read-back, persistent reference workers and batched inference. Retain bounded storage and strict validation at source/admission/checkpoint/finalization boundaries. Consider incremental auditing of immutable completed rollouts only if its measured contention and memory cost are acceptable; preserve the audit's coverage and receipts.

Do not re-execute every unchanged frozen baseline evaluation for every treatment. A baseline result may be reused only when team/side/context RNG, frozen policy, opponent, representation, action-selection law and backend are identical; bind it once and retain paired accounting. Distinguish reused evidence from new executions. Calibrate storage/host budgets using this complete workload, including supervised work and recovery.

## Completion contract

One implementation package should contain the executable teacher/mixture path, tactical diagnostics, bounded actual learning and recovery checks, exact evaluation contract, integrated cost measurement and the frozen multi-seed proposal. Review the changed learning contract and any new evaluation scope together. The existing admission and this plan do not authorize a new campaign; obtain one exact compute decision when the package is concrete.

After that decision, run all approved training, recovery, evaluation and audit stages without routine intermediate permission stops. Preserve failed attempts and keep negative/inconclusive outcomes. Deliver one measured result with a clear choice of the next bottleneck. If tactical competence improves, the following major package can add a latency-matched search ablation; do not use search to conceal an unmeasured policy weakness or assume it will compensate for incorrect value/action estimates.
