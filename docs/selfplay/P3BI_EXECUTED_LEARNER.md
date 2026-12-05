# P3BI: executed PPO, recovery, evaluation and artifact audit

Completed 2026-10-25T19:55:45.586023-04:00. The exact accepted three-team pilot **passed end to end**.
It performed **144 unique training games and four AdamW/PPO steps**, recovered
the live second-round checkpoint in a fresh process, and completed all 144
scheduled native/reference evaluation executions. The full audit passed.
This completes roadmap milestone 1 as an executed functional learner result.
It does not establish reproducible strategic improvement or competitive strength.

## Execution and authority

The independent P3BH acceptance was consumed without changing its 327 execution
sources, configuration, schedules, admission or model. Its exact command ran
once at `tmp/selfplay-p3bi-learner-pilot-01`; a fresh-output check now rejects
reuse. No replacement games, retries, sample extensions or new team admissions
occurred. All historical artifacts, reports, failed evidence and unrelated work
were preserved. The approved roadmap itself is unchanged.

- Acceptance: [sealed receipt](C:/Projects/Fun/PokemonChampBot/tmp/p3bh-independent-review-01/acceptance/run-manifest.json).
- Exact argv: [pilot invocation](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bi-start-01/pilot/invocation.json).
- Pilot: [sealed run](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bi-learner-pilot-01/run-manifest.json), SHA256 `e349d4328b82ab0f1e1d6062a88f011d28f29bafd5c8a1b98d9c1af0ad344556`.
- Audit: [sealed audit](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bi-pilot-audit-01/run-manifest.json), SHA256 `975fffcf7ed01bf847ff4938094f018f3345c6ec0cfe0259a4e6b0491f977161`.
- Regulation and format derive from `config/regulation.py`: {'code': 'MC', 'doubles_format': 'gen9championsvgc2026regmc'}.

CUDA with six active native slots, maximum inference batch 12, a from-scratch
509,602-parameter policy/value model, terminal reward, gamma 1, lambda 0.95,
two epochs per 72-game rollout and microbatch 16 remain project defaults.
Microbatch gradients accumulate into one full-rollout step per epoch; the
actual run therefore has four primary optimizer steps, not one per microbatch.
These settings are not disclosed author hyperparameters or an 8.7M-model
performance replication. No diagnostic-task or previous pilot weights were loaded.

## Primary learning

There are 2,095 training boundaries and 3,725
eligible player decisions, including 288 ordered-preview decisions. All games
ended genuinely; zero cutoffs were replaced, bootstrapped or treated as draws.
The training allocation contains all nine ordered team pairings in CTS and OTS,
four games per pairing/mode cell per round. Both player streams contribute
same-player terminal returns; waiting states create no artificial decisions.

- Round 1: 72 games, 1,044 boundaries, 1,852 player decisions, 2 optimizer steps. Critic training-batch MSE 0.965373 → 0.895971; final approximate KL 0.006568. Initial entropy 3.290350 nats.
- Round 2: 72 games, 1,051 boundaries, 1,873 player decisions, 2 optimizer steps. Critic training-batch MSE 0.895059 → 0.806060; final approximate KL 0.004742. Initial entropy 3.277350 nats.

All recorded losses, gradient norms, parameters and AdamW moments are finite.
KL stopping did not trigger. The audit reproduced every stored behavior
log-probability/value and expanded same-player GAE, the initial learning
summaries, and final post-update KL/value MSE from the appropriate checkpoints.
Intermediate epoch losses/gradient norms are checked finite and are bound by
the exact independent recovery trajectory/learning-metric match; the read-only
audit does not perform another PPO update. Critic MSE improvements above are
on training batches and are not evidence of held-out playing strength.

Initial parameters: `132a919111bbd033b26579d5fa295d40ad702bf6281c44f0f4560bddf8a9e52a`.
Final parameters: `3e432bbf9580997496d7c24c61a0f668d8b3bd1b1a5a66f7cb59c764edc684cb`.
Usable offline checkpoint: [checkpoint 2](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bi-learner-pilot-01/checkpoint-2/run-manifest.json).
Its contract, optimizer and RNG state remain attached; no live policy default changed.

## Recovery and exact accounting

The second round saved an unfinished checkpoint after five synchronous ticks,
with six live games, 30 committed native prefix boundaries, nonempty AdamW
state and exact model/optimizer/global/player RNG bindings. A real fresh child
replayed the committed prefixes and completed the same 72-game round.
Its game file hashes, learning metrics, final model, optimizer, global RNG and
all per-player generator states match uninterrupted execution exactly.
The 72 recovered games and two replayed optimizer steps receive **zero new
training credit**. The parent, child, reference process and guard have durable
normal exits; no surviving descendants or forced cleanup occurred in the pilot.

The audit reconciles **360 backend game executions / 5,342 boundaries /
9,496 decision records**: 144 primary training games, 72 recovery replays and
144 evaluation backend executions. Exactly 144 games count as new learning
data. Checkpoint recovery is synchronous committed-prefix replay, not opaque
native-handle serialization or general asynchronous/recurrent recovery.

## Evaluation

Both baselines used the frozen 36-context schedule, balanced over team pairing,
mode and learner side. Each context ran on both native and reference; the same
contexts were also reused between the two baselines. The statistical unit is
the context, not the backend execution, boundary or action.

- Uniform: **20 wins, 16 losses, 0 draws** on reference; native outcomes match.
- Frozen initial: **22 wins, 14 losses, 0 draws** on reference; native outcomes match.

All native/reference actor/action/public-journal/reward/terminal semantic hashes
match. Stored neural behavior probabilities and values match their respective
final/initial models within the fixed tolerance; uniform probabilities are
recomputed analytically. Every pairing/mode/side stratum remains present.
These are tiny fixed-seed transfer results. No primary improvement hypothesis
or broad strength gate was declared for this smoke pilot; no competitive,
family-holdout, search or external performance result is claimed.

## Measured whole-package cost

The prelaunch notice estimated 4–8 minutes for execution. The actual guarded
pilot took **353.54 seconds (5.89 minutes)**;
its internal operation timer was 322.91 seconds. The accepted operation
limit was 900 seconds and the process-tree outer limit 960 seconds. The guard
held Windows awake and released the hold. No unexplained elapsed interval
occurred in this run; old unexplained intervals remain in their original evidence.

- Primary collection: 55.86 s, 2.58 complete games/s,
  66.69 actor decisions/s.
- Primary packing: 22.01 s; serialization: 21.61 s.
- Primary pre-update behavior/GAE check: 2.29 s.
- Primary PPO updates: 16.34 s, 227.95 rollout
  samples/s including two gradient passes and in-update validation.
- Primary listed components total: 118.12 s. Pool setup, complete checkpoints,
  closing guards and other unlisted orchestration are not silently assigned to it.
- Fresh-process recovery command: 87.14 s,
  including child preflight, prefix reconstruction, collection, storage and updates.
- Stored-artifact audit: 129.38 s outer / 123.61 s internal,
  with zero new battles or optimizer steps.
- Pilot sampled process-tree RSS peak: 5.40 GiB. Audit peak:
  3.02 GiB. Sampling interval is about 0.5 s; these are not exact OS peaks.
- Pilot observed CPU-time lower bound across lifetime-keyed sampled processes:
  345.20 CPU-seconds. Short-lived processes or final sampling fractions
  can be missed, so this is not presented as exact total compute time.
- Parent CUDA allocator peak: 228.70 MiB allocated,
  642.00 MiB reserved; per-process allocator values,
  not whole-device or combined parent/child memory.

Collection, optimizer work and post-run audits have separate timers. The prior
5.39× matched CUDA figure remains a gradient-component measurement. Primary
updates here took 4.6% of pilot wall time; recovery has
its own update cost. CPU actor/state conversion, packing, storage and redundant
trust-boundary work deserve profiling before more GPU tuning. Do not infer a
whole-pipeline speedup from the isolated CUDA number.

Observed launch-to-audited-report interval at sealing: 1044.67 s. This
includes audit implementation/checks and report preparation while the pilot ran,
plus post-run work; it is distinct from process execution time. The durable
completion receipt adds actual finalization exits and the final end timestamp.

Keeping today's rollout/update contract, 3 × 4,096 primary games would project
to about 2.80 hours of the measured primary components alone.
Evaluations, checkpoints, recovery, audit and orchestration add substantial cost;
a rough planning envelope is 4–6 hours on this host for the unchanged narrow
domain. This is **not an approved budget or a launch**. Calibrate the next
controller/cohort workload, then freeze and announce its actual resource cap.

## Audit implementation, tests and preservation

The new read-only auditor checks exact artifact membership (including added-file
and substituted-path rejection), all four checkpoint states, signed terminal
rewards, raw same-player chains, legal candidates, optimizer hyperparameters and
steps, saved live prefixes, complete recovery equality, per-player RNG advancement,
all mixed-policy evaluation behaviors and strata, source bindings and actual
process exits. It archives a 330-source capsule: the 327 unchanged accepted
execution sources plus the new module, CLI and tests.

**30 new targeted audit tests passed** in 6.58 s of pytest time. They include
CPU/CUDA RNG-consumption controls, malformed clocks/rewards/behavior, optimizer
corruption, missing/bool/nonzero exits, descendant cleanup, added files and path
substitution. The accepted 245-test independent learner review is reused; the
unchanged execution suite was not needlessly rerun. A separate process-tree
guard control intentionally timed out an owned two-process fixture, verified
both processes were cleaned up and power released, without any battle or model update.

New executable files:
- [Auditor module](C:/Projects/Fun/PokemonChampBot/src/doubles/selfplay/three_team_pilot_audit.py).
- [Audit CLI](C:/Projects/Fun/PokemonChampBot/scripts/audit_selfplay_three_team_pilot.py).
- [Targeted tests](C:/Projects/Fun/PokemonChampBot/tests/selfplay/test_three_team_pilot_audit.py).

Actual argv, PIDs, durable exits, stdout/stderr, JUnit, CPU/RSS samples and power
receipts: [start folder](C:/Projects/Fun/PokemonChampBot/tmp/selfplay-p3bi-start-01). The pilot and audit manifests enumerate
all their immutable files. The final release verifies unrelated preexisting
files unchanged, except additive handoff/continuation entries; prior bytes are
saved. Existing two-team and three-team admissions, frozen sources, regulation,
corpus/splits, helper/live behavior and all historical evidence remain unchanged.

## Continuation: next major delivery

Follow [the accepted roadmap](C:/Projects/Fun/PokemonChampBot/docs/selfplay/EXECUTION_ROADMAP.md)
milestone 2 as one integrated development package: configurable multi-seed
experiment controller, deliberate rollout/update-frequency contract, frozen
opponent population, held-out evaluation and checkpoint selection, together
with cohort-level diversity support or a separately reviewed reference-training
route. Select teams by family yield and shared mechanics, preserve all family
splits, and measure end-to-end cost. Present one exact executable larger-run
proposal for consequential learning/domain/compute review, not a sequence of
preparation-only milestones. The suggested 3 × 4,096 games and 24–64-team cohort
are planning targets, not current authority.

Admission remains **three teams**. Larger training, additional admissions,
paid compute, public ladder play, deployment and emulator input remain outside
this pilot's accepted scope. Playing strength is **unmeasured**.

Final release: `tmp/selfplay-p3bi-final-release-01/run-manifest.json`.
Durable completion: `tmp/selfplay-p3bi-completion-01/run-manifest.json`.
