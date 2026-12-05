# Performance-oriented self-play VGC replication plan

For new development use the [November build plan](selfplay/BUILD_PLAN.md).
The October proposal below records the assumptions behind the original work.

**Prepared:** 2026-10-10. **Audience:** the next implementation agent.
**Primary reference:** mikumiku37. **Status:** plan only; the offline matrix-search
foundation exists, but no fast simulator or newly trained competitive policy exists.

## 1. Objective and definition of success

Build an independent VGC agent that can credibly approach the reported playing
strength of mikumiku37, using the public recipe: fast accurate doubles simulation,
an own-perspective actor/value network, terminal-reward PPO self-play against a
population, and simultaneous-action search at inference time. Preserve an
independently measurable policy-only model. Architecture resemblance, passing
unit tests, and beating random opponents do not establish performance replication.

Use three distinct completion labels:

1. **Engineering reproduction:** the complete supported-format pipeline trains
   from scratch, resumes reliably, plays full matches with legal actions, and
   agrees with the reference mechanics and information contracts.
2. **Strong internal reproduction:** predeclared, sealed evaluation demonstrates
   improvement over the existing bot and a diverse frozen population; search
   adds measurable strength within its latency budget; results survive multiple
   seeds and team-family holdouts.
3. **External performance replication:** contemporaneous evaluation against
   strong independent opponents or a comparable public ladder demonstrates
   comparable strength, with format, date, team selection, games, uncertainty,
   and compute disclosed. If this evaluation is unavailable, leave this label
   unachieved. Internal Elo is not Showdown Elo, and rank #1 is not portable
   across populations or dates.

Historical context, not a guaranteed target: Shao reported a policy-only peak
of 1747, search peak of 1857, 81.2% GXE, and 248–110 in the search account's
358-game climb. These were not matched experimental arms. Train toward strength
and validate it; do not claim a 110-Elo improvement from that comparison.
[Source: opening post](https://www.smogon.com/forums/threads/3789199/post-11151515).

**Deliverables:** versioned engine and observation contracts; validated corpus;
reference and fast backends; actor/value model; PPO collector/learner; league;
belief/search integration; benchmark and evaluation commands; reproducible
checkpoints and reports; final report stating which completion labels passed.

## 2. Read first and protect existing work

Workspace: `C:\Projects\Fun\PokemonChampBot`.

Read `AGENTS.md`, `.cursor/rules/python-environment.mdc`, `docs/AGENT_HANDOFF.md`,
`README.md`, `docs/architecture_map.md`, then
[the research dossier](SELF_PLAY_REPLICATION.md) and
[the dated source inventory](research/vgc_bot_sources_2026-10-10.json).
They contain coverage of all 10 thread pages and all 26 author posts. Revisit
specific source posts when needed; do not restart the entire research exercise
or present speculative details as the authors' implementation.

Use `C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe` (Python 3.11).
Derive runtime regulation and format identifiers from `config/regulation.py`.
Historical dataset labels may remain historical; new executable code must not
hardcode regulation IDs or paths. Record the resolved regulation in artifacts.

The worktree contains substantial unrelated, uncommitted helper, perception,
and other work. Inventory it before edits. Preserve it; do not reset, clean,
commit it wholesale, or silently upgrade the adjacent Showdown checkout.
Prefer a dedicated `src/doubles/selfplay/` package and new experiment configs.
Keep existing checkpoints, trainers, helper behavior, and live policy defaults
usable throughout. The direct-reader authority/tap restrictions and helper
clean-build pause remain as documented in the handoff.

This plan covers offline implementation, testing and training preparation.
Read-only hardware inspection and bounded local tests are appropriate. Do not
interpret it as a cloud spending budget or an instruction to launch public
ladder play, deploy changes, or send emulator inputs. Honor any additional
authorization the user supplies when handing over this plan. Routine completed
milestones do not require a new approval question.

## 3. Reference facts versus project choices

**Disclosed for mikumiku:** approximately 8.7M parameters; own-perspective state
plus static dex features; no replay imitation; terminal rewards; search-free
PPO training; roughly 1,260 tournament teams, some imputed spreads; conditional
slot actions with targets and pair legality; about half current-policy opponents
and half historical PFSP-like opponents. Search evaluates successor states using
a value network and regret matching. The engine is private Rust code.
[Sources: opening post](https://www.smogon.com/forums/threads/3789199/post-11151515),
[technical reply](https://www.smogon.com/forums/threads/3789199/post-11157570).

**Disclosed operational measurements:** 8,192 battles × 32 rollout steps;
~100k collection steps/second including inference; learning ~70% of wall time;
~7k random battles/second/core; ~330M training games in 48.3 hours on an RTX 5090.
These counters describe different workloads. Their precise counting conventions
and all implementation details are not published. Measure our own end-to-end
rates; do not equate random-simulator throughput with training throughput.
[Source: technical reply](https://www.smogon.com/forums/threads/3789199/post-11157570).

**Not disclosed:** exact observation layout, architecture dimensions, learning
rate, PPO epochs/minibatches/clipping, GAE lambda, value scaling, snapshot
schedule, preview model, world posterior, information-set handling and the
worst-case/expected-value blend. Defaults below are project starting points,
subject to documented ablation, not recovered author settings.

Jaxcalibur motivates an opponent-action auxiliary head and careful hidden-state
handling. Nessie motivates later chance enumeration and selective expansion.
Neither is a reason to mix incompatible training recipes before reproducing a
strong policy-only baseline. See the dossier for their separate assumptions.

## 4. Existing components and proposed ownership

Existing code to reuse after checking its contracts:

- `src/doubles/planning/matrix_game.py`: small zero-sum solver with average
  strategies and restricted-game bounds.
- `src/doubles/planning/simultaneous_search.py`: weighted world/chance evaluation,
  bounded batches, reproducible seeds and explicit work accounting.
- `src/doubles/planning/showdown_matrix_evaluator.py`: ordinary-turn reference
  adapter. It currently rejects pivots/forced replacements; its observation
  projector is supplied by the caller and has not established a trained model's
  leakage safety.
- `src/doubles/rl/state_fork_collector.py` and
  `scripts/showdown_state_fork_bridge.js`: exact local snapshot/restore/reseed
  bridge. Inspect pin validation rather than assuming it proves the whole build.
- `src/doubles/battle/joint_action_scorer.py`, `move_order.py`, and
  `src/doubles/data/action_space_spec.py`: existing joint action semantics.
- `src/doubles/teams/team_corpus.py`, `src/doubles/rl/team_scheduler.py`, and
  `symmetry.py`: corpus provenance, sampling and side transformation patterns.
- `src/doubles/rl/league.py`: immutable members, payoff records and evaluation
  helpers. Its current sampler is not automatically the proposed 50/50 league.
- `src/core/model/transformer_bot.py`, `semantic_policy.py`, and
  `preview_model.py`: architectural references, not pretrained requirements.

Important non-reuse decisions:

- `scripts/train_league.py` currently initializes the actor from BC through
  `init_bc_actor_weights`; starting it with default flags is not from-scratch
  replication. Prefer a separate trainer with no implicit BC loading or anchor.
- `terminal_potential` in the existing reward code still shapes rewards. The
  new baseline needs a separately named terminal-only reward contract.
- `bounded_lookahead.py` and helper damage calculations are not full-turn search
  simulators. Do not relabel them or substitute them for missing mechanics.
- Do not squeeze a richer model into the old `(39,25)` representation without
  a new feature version. Preserve the old inference path for comparison.

Proposed new paths (design targets; most do not exist yet):

```text
config/selfplay/                   experiment recipes and resolved-schema version
src/doubles/selfplay/
  contracts.py                    knowledge, decision, transition and run contracts
  reference_env.py                 structured local Showdown environment
  observation.py                  own-perspective encoder and knowledge updates
  actions.py                      semantic candidates, masks and compatibility codec
  fast_env.py                     Python batch facade over native backend
  model.py                        actor/value/preview/auxiliary heads
  rollout.py                      versioned, player-perspective collection
  ppo.py                          terminal-only PPO/GAE and optimizer
  population.py                   current/historical sampling and immutable snapshots
  beliefs.py                      evidence-consistent set/roster particles
  search.py                       policy/value and information-set search adapter
  evaluation.py                   sealed match schedules and paired inference
tools/vgc_sim/                    proposed Rust crate, bindings and mechanics tests
tests/selfplay/                   contracts, mechanics, learning and integration tests
scripts/benchmark_selfplay.py     microbenchmarks and full collector/learner timing
scripts/train_selfplay.py         bounded, resumable training entry point
scripts/evaluate_selfplay.py      frozen schedule evaluation entry point
docs/selfplay/                    contract specs, coverage and phase reports
```

Names can change to fit the repo. Keep one authoritative owner for each contract.
Reference existing types where useful; do not build a second live tracker.
Training models/data/reports go under ignored `models/`, `data/`, `runs/`, or
`tmp/`, while small specifications, fixtures and configurations remain source.

## 5. Dependency order and milestone reporting

Critical path:

```text
P0 provenance and baseline
  -> P1 corpus/rules contract
  -> P2 complete reference environment and knowledge/action contracts
  -> P3 fast backend, differential validation and throughput gate
  -> P4 actor/value/preview model
  -> P5 PPO collector and terminal-only learning
  -> P6 league pilots and scaled policy training
  -> P7 belief-aware search integration
  -> P8 controlled strength evaluation
  -> P9 external evaluation and optional shadow transfer
```

P4 model work can start after P2 using the reference backend while P3 matures.
P7's belief fixtures can be designed after P2, but search-strength claims require
the trained/calibrated model and a validated simulator. P8's evaluation harness
must be built early, before choosing the winning checkpoint or hyperparameters.
These dependency observations do not require creating extra agents.

At each phase, record: changed files, executable commands, exact input/build
hashes, test outcomes including skips, measured metrics, unresolved issues and
the next executable step. Mark a gate passed only from evidence. Make a runnable
vertical slice before opening the next layer; avoid a large collection of stubs.

## P0. Inventory, reproducibility and baseline

**Tasks**

1. Inspect current diffs and existing search code. Re-run the focused regression
   group below; investigate new failures without folding unrelated fixes into
   the experiment. Previous evidence was 69 passed, not a perpetual guarantee.
2. Read `config/simulator/pokemon_showdown.json`; compare it with the actual local
   checkout, working-tree patches, generated `dist`, dex and format definitions.
   A hash of `dist/sim/index.js` alone does not cover imported modules. Produce a
   canonical tree manifest of all loaded simulator/data sources and artifacts.
   Resolve mismatches explicitly; never rewrite the pin just to pass validation.
3. Inventory CPU model/core count, RAM, GPU/VRAM, CUDA/PyTorch versions, Node,
   compiler/Rust availability, disk space, and OS constraints. No hardware class
   or paid service is assumed. Record feasible native and Python build commands.
4. Create a run manifest schema containing code revision plus dirty-patch/tree
   digest, engine build, format/rules, corpus/splits, feature/action/reward schema,
   optimizer settings, RNG seeds, machine, limits and outputs. Hash the fully
   resolved configuration; relative defaults alone are insufficient.
5. Freeze available current BC/PPO baselines by content hash and team binding.
   Distinguish missing checkpoints from a zero-strength baseline. Establish a
   small paired evaluation schedule using the existing local environment.

**Acceptance**

- Focused tests run, with real Node/Showdown execution recorded separately from
  skips. Run manifest and simulator discrepancies are explicit.
- Checkpoint hashes, a frozen baseline schedule and a hardware report exist.
- No pre-existing policy/helper behavior or source capture was changed.

Existing verification command:

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -m pytest `
  tests/test_simultaneous_search.py tests/test_joint_action_scorer.py `
  tests/test_joint_slot_mask.py tests/test_state_fork_collector.py `
  -q -p no:cacheprovider --basetemp tmp/selfplay-p0
```

On this machine, restricted local socket initialization has stalled poke-env
imports. Use the documented outside-sandbox offline test route if it recurs;
do not call an import timeout a learning or simulator failure.

## P1. Corpus, regulation and coverage specification

**Tasks**

1. Audit existing tournament team sources and corpus tooling. Assemble a
   diverse, source-traceable corpus under the selected current rules. Aim for
   the same order of diversity as the disclosed ~1,260 teams, but report actual
   unique teams/families rather than padding with near-duplicates.
2. Preserve source URLs, retrieval date, original rules, original paste and
   normalized semantic set IDs. Tag each spread as known, imputed or unknown.
   Champions stat points and conventional EVs must not share an unlabeled field.
   Validate HP/non-HP stats, nature and legal point budgets against the engine.
3. Validate every team under the pinned target format. Previous-regulation
   material is an input source, not automatic permission to use obsolete rules
   or illegal sets. Explicitly convert, reject, or run a separate historical arm.
4. Group duplicates and near-duplicate team families, then seal approximately
   80/10/10 train/development/final families, stratified where feasible by
   archetype/source/time. Exact small-corpus fractions may change with a recorded
   rationale. No family, spread variant, or duplicated source crosses a split.
5. Generate a transitive mechanics inventory from the corpus: species/forms,
   moves, abilities, items, field conditions and mechanics they can create.
   Include interactions and legal off-corpus opponent choices. Publish the
   supported domain and known unsupported cases before writing the fast engine.
6. Freeze a selection protocol for deployment teams. Choose finalists using
   development self-play only; final evaluation uses both fixed selected teams
   and unseen families. Keep the two outcomes separate.

**Acceptance**

- Every admitted team is validated; no silent default spreads or clipped stats.
- Split/family leakage checks pass; archetype coverage and exclusions are reported.
- Machine-readable mechanic inventory and imputation provenance exist.
- A small legal smoke corpus and broad training/development/final corpora are
  independently addressable by immutable manifest hashes.

## P2. Complete reference environment and information contracts

**Design boundary**

Separate `FullBattleState` (simulator-only), `PlayerKnowledge` (what that player
has observed), `Observation` (model input), and `DecisionRequest` (legal choices
for a player at a specific phase). Truth used for auxiliary labels is allowed
only in the loss target, never embedded into the actor's observation or mask.

**Tasks**

1. Extend the local Showdown bridge with structured observations, requests,
   transitions and batched operations; eliminate repeated text parsing from the
   training hot path. Public events still update knowledge; structured access
   must not grant either actor hidden information.
2. Implement preview, ordinary move choice, single/double forced replacement,
   pivot interruptions, one-sided wait requests, turn completion and terminal
   outcomes. Expose interruptions as real decisions, not arbitrary auto-choices.
   Pending opponent actions remain hidden. Both actors choose at simultaneous
   boundaries before either can inspect the other's submitted action.
3. Define `advance_until_decision` separately from `resolve_complete_turn`.
   A full turn may include several decision requests; counters and rewards must
   distinguish them. For search, a continuation policy handles real interruptions
   before the next ordinary turn boundary. Log its identity and decisions.
4. Maintain each player's persistent knowledge across switches, fainting,
   reveals and resets. At CTS preview expose only information actually public;
   at OTS expose the relevant sheet fields but not hidden stat spreads or brought
   reserves. Keep a separately named perfect-information diagnostic mode.
5. Define canonical semantic actions: move, actor slot, explicit target/default,
   switch roster identity, mechanic flag, or legal pass. Reuse the 107-entry
   codec where its semantics are sufficient; version any extension. Team order
   is not species identity, and absent slots are not arbitrarily selectable.
6. Produce complete legality, including pair restrictions and a feasible first
   action mask (every selectable first action must admit at least one second
   action). Mask knowledge must match the real request; do not remove actions
   because a hidden immunity makes them ineffective or a hidden switch-in
   changes their outcome. No all-masked softmax or fabricated pass fallback.
7. Preserve weather/terrain durations, screens, Trick Room/Tailwind, status and
   relevant counters, forms/types, move PP, revealed sets, active/bench/brought
   distinctions, move-history evidence, and public HP uncertainty. Unknown and
   zero need separate encodings. Static dex features are game data; computed
   damage/speed recommendations stay out of the Shao-style actor baseline.

**Acceptance**

- Complete games run from preview to terminal with both p1/p2 perspectives.
- Each decision phase has a recorded fixture, including simultaneous double
  KO, pivots before later queued moves, trapping, no legal bench and terminal
  outcomes during residual effects.
- Perturbing unrevealed opposing sets/stat points/bench HP leaves an actor's
  observation, policy logits and legal request unchanged when its information
  and true observable request are identical. Later real reveals update them.
- Independently sampled private states do not leak through IDs, ordering,
  masks, RNG state, pending choices, summary fields, or cached tensors.
- Snapshot round trips and sibling branches preserve all battle and knowledge
  state, including after errors. Public event sequences agree with reference.
- Action encode/decode round trips, side swaps and slot/team permutations are
  verified against explicit target remappings; do not assume all ordering is
  tactically irrelevant.

## P3. Fast doubles simulator, validated before scale

**Preferred direction:** Rust CPU engine with Python batch bindings, because it
matches the primary reference's division of work. This is a project choice.
Retain the reference backend behind the same protocol. Reconsider the language
only if a measured vertical slice provides a clear reason, not as an open-ended
framework comparison.

**Implementation sequence**

1. Define compact typed state, stable numeric dex IDs, dense arrays, cheap
   cloning and per-environment RNG streams. One batched call should advance
   many independent environments without per-battle Python callbacks. Separate
   engine state from player knowledge. Export contiguous observations/candidates
   directly or through a measured vectorized encoder.
2. Implement one small legal doubles matchup end to end: preview, target choice,
   actions, damage, Protect, switching, a faint, replacement and terminal result.
   Drive it with legal random policies and record every reference discrepancy.
3. Expand by mechanic family: ordering/priority/ties; targeting/spread/redirection;
   damage/stat modifiers; status and volatile lifecycle; entry/end-turn effects;
   weather/terrain/screens; items/abilities; Mega transitions; pivots/replacements;
   multi-turn/conditional moves; PP/Struggle; Perish/trapping. Derive the exact
   list from P1 and explicitly include uncommon legal adversarial cases.
4. For differential tests, either match Showdown's random draw order or inject
   semantically named chance outcomes into both engines. The same integer seed
   in different RNG implementations is not a pathwise correctness test. Use
   enumeration/distribution checks when draw alignment is impossible.
5. Compare canonical state plus future-relevant counters and pending queues,
   not only current HP and winner. Minimize failing sequences into fixtures and
   add them permanently. Exclude logging timestamps from semantic comparisons.
6. Expose deterministic stepping, batch reset, requested decision masks, compact
   clone/restore, explicit terminal reasons and optional chance controls. Bounds
   checks and failed mechanics must produce structured errors. No silent
   approximation of unimplemented moves or dropped transitions.
7. Benchmark complete games and decisions across random, heuristic and evolving
   learned policies. Include cloning, observations, action enumeration, Python
   transfer, inference, terminal resets and snapshots. Report warm/cold costs,
   p50/p95 latency, memory, thread counts and hardware.

**Acceptance**

- No known discrepancy remains in admitted mechanics. A restricted prototype
  corpus is labeled as such; broad-performance claims wait for broad coverage.
- Proposed minimum stress campaign: 100k checked decision boundaries and 1k
  full differential games, plus curated rare-mechanics tests. Increase coverage
  for underrepresented interactions; raw counts alone do not prove correctness.
- Separate stochastic distribution checks match reference frequencies within
  predeclared confidence tolerances; deterministic checks require equality.
- Unsupported inputs fail explicitly. Training-corpus exclusions and external
  coverage gaps remain visible in all reports.
- Engine is measurably faster on the same workload without a correctness loss.
  A useful early target is >=10× the structured reference batch path; the final
  gate is a credible end-to-end campaign within the available compute budget.
  Neither 650× nor 7k random games/core/second is an automatic pass requirement.

**Do not scale if:** throughput comes from omitting mechanics, skipping knowledge
updates, shortened artificial games, leaking hidden state, or measuring random
battles while reporting learned-policy training rates.

## P4. Actor, value, opponent prediction and preview

**Initial model specification — our defaults**

- PyTorch, noncausal transformer over typed entities: shared field/side state,
  own/opponent roster and actives, move/action candidates, and recent public
  events. Persistent knowledge carries older revealed information even if the
  event window is bounded. Use explicit categorical IDs and numeric features;
  avoid new hashed-identity collisions.
- Start with width 256, 6–8 blocks, 8 attention heads, FFN width 768–1024,
  pre-normalization and dropout 0. Adjust vocabulary/head sizes to a measured
  total around 8–10M parameters; do not claim 8.7M fidelity from a parameter
  count alone. Log training/inference cost and compare a smaller model at fixed
  wall time if utilization is poor.
- Shared embeddings for static species/types/base stats/moves/items/abilities;
  dynamic features include knowledge flags and phase. No damage-calculator,
  external usage-statistics, or speed-resolver inputs in the primary arm.
- Policy: `pi(a,b|I) = pi0(a|I) * pi1(b|I,a)`, where each action already
  contains its target. Implement a learned pair interaction (for example
  candidate embeddings conditioned on the first selected action), with full
  joint legality. Enumeration and PPO use exactly the same factorization.
- Value: root/player-perspective expected signed terminal result in [-1,1].
  A tanh scalar plus squared-error regression is the initial baseline; if using
  a probability value, explicitly convert `v=2*p-1` including draw semantics.
- Optional opponent-next-action head, supervised on the opponent's committed
  choice from the actor's information before that choice. Unobserved/censored
  labels are masked. Treat it as a Jaxcalibur-inspired ablation, not a confirmed
  Shao component. Avoid using an actually executed move as the label when the
  committed choice was prevented by fainting/flinch or altered by mechanics.

**Preview**

Learn selection and lead placement rather than freezing `/team 1234`. A simple
starting implementation is four autoregressive picks without replacement for
the ordered submitted party, with the first two becoming the active slots.
There are 360 ordered four-of-six selections; if bench order is quotiented out,
prove that it does not affect protocol/action semantics and account for the
equivalent action probability. The existing preview model uses unordered
combinations and therefore is not automatically this policy.

Use the same information contract and terminal outcome objective for preview;
its log-probability must participate in PPO. Track lead/brought diversity and
preview value calibration independently. Compare a fixed/scripted preview only
as a measured diagnostic baseline.

**Acceptance**

- Parameter count and feature/action versions are recorded; model initializes
  without any BC checkpoint or external pretrained battle policy.
- Tiny curated tasks establish learning of coordinated targeting, Protect plus
  attack, switching restrictions and target remapping. Do not mistake memorizing
  these tests for game strength.
- Exact enumeration on small legal spaces matches sampling frequencies and
  joint log-probabilities. `logp = logp0 + logp1`; entropy is the conditional
  joint entropy, not the entropy of two independent heads.
- All learned heads are differentiable, finite and covered by masking tests.
  Padding/permutation/side transforms and hidden-state invariance tests pass.
- Saved/reloaded checkpoints reproduce inference with matching contracts;
  mismatched schema/dex/action versions fail clearly.

## P5. Terminal-only PPO and a correct collector

Build a dedicated path rather than modifying the BC-initialized trainer into an
ambiguous hybrid. Existing PPO utilities may be reused where contracts match.

**Transition and learning rules**

1. Rewards are zero between decisions and +1/-1/0 for a genuine win/loss/draw.
   No HP, faint, damage, setup, cycle, illegal-action or timeout shaping in the
   primary arm. Illegal actions are an implementation failure, not a way to
   teach legality. Do not redefine unfinished games as draws.
2. Use each player's fixed perspective across its own trajectory. On terminal
   completion assign the result to the appropriate last decision for each
   collected side. A player with no further action can still receive a terminal
   outcome. Do not apply an alternating-player sign flip to a same-player GAE
   stream or duplicate rewards at multiple phase boundaries.
3. Start with gamma=1 and GAE lambda=0.95 as project choices; Shao's exact values
   are unknown. A rollout boundary bootstraps from the same player's next valid
   observation/value. True terminals do not bootstrap. Administrative cutoffs
   are marked censored and, where possible, preserve continuable state; never
   bootstrap from the next reset battle. Corrupt transitions are quarantined.
4. Every rollout stores legal masks/candidates, selected joint/preview action,
   old joint log-probability, old value, player/episode ID, phase, policy version,
   next-state/boundary semantics, reward and critic targets. Keep hidden truth
   separate from actor tensors and tagged for approved auxiliary targets only.
5. Snapshot the behavior policy for collection and do not update it mid-batch.
   Initially use synchronous collection/learning; only add asynchronous actors
   after measuring a bottleneck and defining a policy-lag policy. Historical
   opponent actions are not current-policy PPO samples.
6. Where two current policies play, both perspectives may contribute samples;
   log that convention. One completed battle is still one game. Keep identical
   definitions when comparing batch size and throughput to the reference.

**Starting optimizer recipe — tunable, not author settings**

- AdamW; learning rate 3e-4, clip ratio 0.2, value-loss coefficient 0.5,
  entropy coefficient 0.01, max gradient norm 0.5, two PPO epochs initially.
- Normalize advantages over the eligible rollout, not accidentally per tiny
  phase bucket. Start with FP32 correctness; permit BF16/compiled execution
  only after parity/finite-gradient checks.
- Optional KL(uniform-over-legal-actions || policy) coefficient starts at zero;
  evaluate a small explicit coefficient as a zero-avoidance ablation. Never
  include illegal candidates in the uniform distribution.
- Opponent prediction coefficient starts at 0.1 when enabled, with loss scale,
  valid-label count and gradient contribution logged. Run a matched disabled arm.
- Use KL diagnostics and an initial per-update stop threshold around 0.02 as a
  guard against destructive updates; record skipped epochs. Tune on development
  results rather than asserting that this is the authors' recipe.
- Small functional configuration first, then ramp battle batch through
  256/1,024/4,096/8,192 as hardware permits, with rollout length 32. Choose
  minibatches from measured VRAM use and utilization, not by multiplying a
  copied constant. Microbatch accumulation must preserve intended loss scaling.

**Acceptance**

- Analytic toy-game tests prove reward perspective, GAE, terminal/censored
  boundaries, preview credit, wait handling and joint probability ratios.
- No-update collection/evaluation produces ratio 1 within precision tolerance;
  resumed optimizer, RNG, league and unfinished games reproduce continuation
  within the declared deterministic/numerical contract.
- Losses/gradients remain finite, masked actions receive no sampled mass, and
  a small learnable adversarial task improves above its predeclared baseline.
- Full-battle smoke training completes, checkpoints atomically, resumes, and
  records policy version and source manifest in every artifact. No claim of
  competitive strength is attached to the smoke run.

## P6. League, pilot training and controlled scale-up

**Population**

Freeze the current rollout policy as opponent for approximately half the games;
sample historical snapshots for the remainder. Early on, with no history, use
current self-play and explicitly report the startup exception. In a historical
game, assign the learner side evenly between p1/p2 and update it only from its
own on-policy samples.

Initial PFSP project choice: sample history with weights proportional to
`0.05 + (1 - smoothed_score)^2`, using a declared prior for unseen matchups.
Keep scores and team schedules separated from final evaluation. Report matchup
counts; a noisy two-game loss should not dominate a large population. Preserve
a bounded archive spanning old, recent and difficult policies; never erase the
external evaluation anchors. Cache/freeze opponents for batched inference and
profile the cost of switching between many networks.

Suggested initial snapshot interval: every 5M learner decisions, adjusted only
after pilots establish whether it produces useful opponent diversity. Snapshot
cadence is our choice. Immutable hash IDs, optimizer-independent frozen inference
weights, manifest recovery and eviction rules must be implemented first.

**Training stages and gates**

1. **Functional smoke:** up to 100k learner decisions on the small corpus, with
   a short wall-time cap. Prove complete episodes, masks, finite updates, saves
   and resumes. A reduced corpus is labeled diagnostic.
2. **Learning pilot:** approximately 1M–5M decisions per seed on a broader corpus.
   Evaluate on development schedules at fixed steps and wall time. Require
   improvement against at least non-random tactical baselines and older snapshots
   without collapse in legality, completion or value calibration.
3. **Architecture/recipe pilot:** approximately 20M–50M decisions for the most
   promising small set of arms. Resolve major information, simulator and reward
   issues now. Freeze a recipe before committing to a large campaign.
4. **Scale:** grow the validated recipe in logged wall-time tranches with atomic
   checkpoints and learning curves. Target hundreds of millions of completed
   games only if measured rates and the available budget make that realistic.
   Do not relabel 330M decisions as 330M games.

Run three independent seeds for the core recipe where feasible. If compute
allows only one large run, say so and retain multi-seed pilots; do not present
single-run sampling uncertainty as training-seed reproducibility.

**Promotion/stop rules**

- Immediate stop/quarantine: illegal actions, hidden-state leakage, unexplained
  simulator mismatches, non-finite learning, corrupted resume state.
- Investigate before spending the next tranche: increasing administrative
  cutoffs, repeated states, flat development strength across several scheduled
  checkpoints, near-zero policy entropy without strength gains, or critic
  calibration worsening as reward improves. Setup/Protect usage alone is not
  evidence of stalling.
- Promote only from predeclared development criteria against a fixed set of
  substantive baselines; random policies are guardrails. Save both latest and
  best-development checkpoints, with the criterion and hashes.
- The final holdout is opened only for a preselected finalist and fixed search
  settings. If it becomes a tuning target, retire and replace it explicitly.

## P7. Beliefs and simultaneous search that respect information

Do this after obtaining a useful policy/value network. Search should amplify a
good model; it is not a substitute for hundreds of missing mechanics or an
uncalibrated value function.

### P7a. Complete-turn known-information search

Connect policy-ranked legal complete joint actions to the existing solver and
the fast backend. Begin with explicit perfect-information fixtures and selected
OTS positions where uncertainty is controlled. Keep that scope in result labels.

Start with eight row actions and eight opponent replies. Include all legal
actions in small positions. Resolve pivot/replacement continuations using a
specified, knowledge-limited policy; evaluate only exact terminal outcomes or
the intended next-turn information state. Batch value inference over all leaves.
Test both root perspectives, no heuristic damage substitution, and no value
sign flip from evaluating the wrong side.

Chance and uncertainty remain separate axes. Start with 16 chance seeds and,
when beliefs are enabled, 16 worlds; sweep chance counts 16/64/128 and world
counts 4/16/32 independently at measured inference budgets. Four chance seeds
are only a diagnostic after the author's instability report.
[Source](https://www.smogon.com/forums/threads/3789199/post-11151602).

For 16 worlds and 8×8 actions, 16 seeds mean 16,384 transitions; 64 mean 65,536;
128 mean 131,072. The current default 65,536-transition budget must be explicitly
raised or adaptively allocated for the latter. Measure actual leaf inference,
interruptions, cloning and p95 latency; the multiplication is not a speed claim.

### P7b. Joint beliefs and opponent information sets

1. Sample consistent whole sets/teams and brought rosters conditioned on public
   preview, OTS mode, revealed moves/items/abilities, public HP and admissible
   history. Do not independently draw item/move marginals into impossible sets.
   Begin with a reproducible training-corpus-derived prior, explicitly labeled
   as our inference-time choice; external usage priors are a separate ablation.
2. Preserve observed facts, update/reweight particles as evidence arrives,
   report effective sample size and reject contradictory particles. Low support
   triggers explicit uncertainty/fallback, not fabricated exact spreads. Evaluate
   posterior coverage on held-out simulated truths. Learned set prediction is
   a later upgrade if the corpus prior leaves systematic gaps.
3. Treat `world_id` as simulator metadata, never a policy feature. Our root
   strategy must be shared across states indistinguishable to us. An opponent
   may condition on its own private set, but not our private information or a
   root action chosen simultaneously. Seed IDs are known to neither actor.
4. Do not simply use the same column index for different moves in different
   worlds. Do not take the union/intersection of hidden legality and fill absent
   actions with zero payoff. The current search API explicitly cannot represent
   this general case; version/extend it instead of relaxing checks silently.
5. First implement a one-sided sampled Bayesian root approximation: group worlds by opponent information
   type `t`, align actions within each type, and optimize one shared root `p`
   against type-conditioned `q_t`. Expected payoff is
   `sum_t P(t) * p^T A_t q_t`. Root regret aggregates over types; each opponent
   regret uses only its type. If multiple latent worlds are indistinguishable
   to the opponent, they share that strategy. This solves variable opponent
   legality, but by itself can still give the opponent knowledge of our actual
   private set through the payoff matrix. It is not the final CTS solution.
6. For CTS, represent both players' private information types and their public
   history-consistent joint belief: `sum_(s,t) rho(s,t) * p_s^T A_(s,t) q_t`.
   Our policy is shared across worlds with the same own information type `s`;
   the opponent policy is shared across worlds with the same opponent type `t`.
   At execution select the strategy for our actual known type. Include plausible
   alternative own-private types from the opponent's perspective rather than
   collapsing its beliefs to our true hidden set. Future public observations
   may split information sets; future private simulator truth may not. Define
   how the prior/posterior and continuation policies are constructed before
   implementing the solve. The exact construction is a project design, not a
   public Shao specification.
7. Test leakage and strategy-fusion counterexamples against small exact
   two-sided Bayesian games, including hidden own items with identical public
   histories. Document residual approximation from finite particles, imperfect
   belief models and policy continuations. A sampled root solve does not make
   the entire imperfect-information game solved.

### P7c. Robustness, action coverage and diagnostics

- Pure minimax is the initial solver objective. The implemented prior blend
  is a project-designed option, not Shao's recovered formula. Sweep its weight
  only after minimax works; retain original and transformed objective gaps.
- Sample mixed strategies during play. An argmax of the equilibrium loses its
  game-theoretic protection. Keep temperature/exploration separate and logged.
- Evaluate omitted-action best responses on a development subset. If truncation
  misses important moves, add candidate expansion/double-oracle checks before
  buying deeper search. Track retained policy mass and action semantic coverage.
- Use common random numbers for sibling comparisons, with an independent RNG
  bank to verify finalist choices. Monte Carlo optimization can overfit its own
  small seed sample. Report conditional RNG error separately from world/model
  uncertainty; do not call it a calibrated total confidence interval.
- Budget both transitions and wall time. On budget exhaustion use a verified
  legal policy fallback or last complete validated solve. Do not average an
  arbitrary incomplete matrix, ignore failed cells, or reuse stale board results.
- Report selected distribution, payoff/candidate labels, bounds, solver gap,
  model/engine/observation hashes, worlds/weights/seeds, continuation policy,
  completed work and fallback reason in a bounded replayable decision record.

**Acceptance**

- Analytic matrix and small Bayesian games match independent LP/enumeration
  references. Exploitability is computed over the actual candidate game and
  clearly distinguished from omitted-action exploitability.
- Hidden-state counterexamples pass; different information types cannot receive
  forbidden knowledge, and equivalent root information shares the same strategy.
- Full-turn mechanics including Perish/pivots/replacements are tested; all
  scored candidates are legal in their represented information states.
- Search beats or justifiably improves on the same policy in paired development
  matches, stays within a declared latency budget and does not regress named
  tactical slices. If not, retain policy-only and diagnose rather than promote.

## P8. Evaluation designed to measure strength

### Frozen evaluation protocol

Before major training, prepare development and final schedules with team-family
splits, opponent versions, root side, chance seeds, budget and matchup tags.
Use a common reference backend for cross-policy strength comparisons once
throughput permits, with identical observation/action adapters. Include a
fast-engine comparison to detect sim-to-reference exploitation.

Each comparison should balance p1/p2 and team assignments. Treat mirrored
games/seed pairs as a dependent block; report paired/block-bootstrap confidence
intervals rather than treating duplicated perspectives as independent battles.
Training-seed variation is a separate uncertainty source. A win is 1, draw 0.5,
loss 0; administrative cutoff/error is separately reported, never silently a draw.

Suggested budgets: 200–400 games for early screens and >=1,000 paired-schedule
games for finalist comparisons, expanded when intervals remain inconclusive.
At an independent 50% score, 1,000 games have about a 3.1-point 95% half-width;
correlation and multiple comparisons can widen uncertainty. Do not claim a
2-point gain from that sample without adequate precision. Prespecify a fixed
final sample size or a valid sequential procedure; repeated peeking is not a
free significance test.

### Opponents and metrics

Use available frozen BC/PPO bots, diverse historical self-play versions,
tactical heuristics, and independently sourced compatible opponents where
actually accessible. Name their strengths/limitations. Mirror self-play alone
can hide shared blind spots. Include an independently trained exploiter against
finalists if budget allows, keeping its training separate from final test teams.

Report:

- Score with intervals, opponent and family breakdowns, p1/p2 balance, and
  several independent training seeds where feasible.
- Policy-only versus search on the same checkpoint and teams, plus comparisons
  at equal training wall time and equal inference budgets.
- Legal-action acceptance, match completion, timeout/censoring/error rates,
  simulator disagreements, total and per-phase decision counts.
- Value calibration/Brier score by phase and archetype, prediction entropy,
  opponent prediction accuracy, belief support and held-out posterior coverage.
- p50/p95/p99 inference latency, memory, transitions/second, collection versus
  learning wall time, total training time and checkpoint size.
- Dedicated slices: rain/sun/snow, Trick Room/Tailwind, Fake Out/redirection,
  Protect/setup, double-targeting, Perish/trapping, pivots, sparse endgames,
  rare legal sets, and teams with imputed spreads.

### Required ablations, prioritized

1. Policy-only versus search with the same weights (primary inference claim).
2. Pure current self-play versus 50/50 historical population.
3. Opponent-action auxiliary head on/off, at fixed training budget.
4. World count versus chance count independently; top-K versus expanded actions.
5. Pure minimax versus explicit prior blend; learned versus scripted preview.
6. Smaller/longer versus larger/shorter network at equal compute, if model size
   is a material bottleneck.

Keep experiments narrow initially: one primary recipe, one control, then the
best justified next comparison. Old shaped-reward/BC systems remain comparison
baselines. Nessie-style search-guided training and mutated teams are optional
later branches with separate names, reward contracts and compute accounting.

**Acceptance**

- Finalist selection used development only; complete final results include
  failures and losing matchups, not only the best seed/team/checkpoint.
- For a declared superiority claim, the predeclared confidence bound exceeds
  50% against the chosen substantive control. Report other comparisons even
  when negative. No critical tactical or reliability regression is hidden by
  an aggregate score; resolve it or narrow the supported claim.
- Fast/reference transfer and information-contract checks still pass for the
  exact final artifact. The test suite is not the playing-strength report.

## P9. External performance and optional project transfer

Prepare a reproducible challenge/evaluation harness that uses the exact frozen
artifact, selected teams and time budget. Public interaction is only run within
the user's authorization and the service's applicable conditions; the plan
itself does not create an account or start laddering. If the reference authors'
bots/weights are unavailable, state that direct comparison was not possible.

External reports must include format/OTS/Bo1 versus Bo3, observation assumptions,
date, opponents, all matches in the declared interval, chosen team protocol,
latency/forfeits and uncertainty. A peak ranking is supplemental evidence.
Nessie's Bo3/OTS result is a separate target from Shao's Bo1 result. Supporting
Bo3 requires an explicit intergame public-knowledge and team-selection contract;
do not silently claim it from successful single-game training.

Only after offline strength is established, add the new model as an opt-in
policy adapter for recorded Champions observations and no-input shadow runs.
Verify public knowledge, HP uncertainty, forms/stat-system differences,
canonical action mapping and timing against the exact model contract. Unsupported
facts/phases produce explicit fallback/unavailability. A complete simulator
state is never reconstructed by reading forbidden opponent-native internals.
No automatic promotion to taps or changes to helper defaults belong to this
milestone. They require the existing separate live-readiness process.

## 6. Compute planning and execution limits

Do not assume the machine has an RTX 5090, that 48.3 hours is transferable, or
that the published simulator rate includes learning. P0 measures hardware; P3/P5
measure the actual loop. Use:

```text
decisions_required = completed_games_target * measured_decisions_per_game
training_seconds  = decisions_required / measured_end_to_end_decisions_per_second
search_work       = worlds * row_actions * column_actions * chance_samples
```

End-to-end training rate must include collection, both sides' inference,
optimizer updates, reset/encoding/transfer and scheduled maintenance. Add
validation/evaluation time separately if excluded from the benchmark. Count
learner decisions, opponent decisions, preview picks, simulator turns and
completed battles separately; document what one sample means.

Illustration only: 330M games at an assumed 30 learner decisions/game require
9.9B decisions. At 100k **end-to-end** decisions/second this is 27.5 hours; at
10k it is 275 hours. These are arithmetic scenarios, not forecasts or a
reconstruction of Shao's counters. Long-game policies can change the estimate.

Every training config should contain `max_learner_decisions`, `max_wall_seconds`,
checkpoint interval, evaluation budget and disk retention. Bounded local smoke
runs are appropriate during implementation. Before a major campaign, present
the measured forecast and consume only the compute/time budget actually supplied
by the user; do not infer a paid cloud budget. If one is not yet supplied, finish
all preparation and leave an exact runnable, resumable campaign command/config.

Suggested reporting checkpoints are the end of P2, P3 and each P6 training
tranche. These are progress reports, not automatic permission stops for routine
work. A small model or a longer run on available hardware may be sensible, but
label it as a budget-adapted experiment and keep the strength objective intact.

## 7. Failure diagnosis and decision rules

- **Fast engine fails differential checks:** minimize failing cases and fix
  mechanics before training more. A stronger self-play score can mean the policy
  is exploiting an engine bug.
- **GPU waits on environments:** profile batch boundaries, cloning, knowledge
  updates, thread scaling and transfer; do not change PPO first.
- **Environment is fast, updates dominate:** profile architecture/minibatches,
  precision and compiler choices; compare wall-time learning, not raw throughput.
- **PPO learns toy games but not full battles:** check terminal attribution,
  masks, preview credit, player orientation, reward scaling, policy lag and corpus
  diversity before adding reward shaping. If a curriculum is used, name it and
  evaluate transfer to the full task.
- **Self-play rises, frozen opponents do not:** inspect league forgetting,
  cyclic exploitation and simulator/model observation mismatches; add historical
  coverage and independent evaluation, not just more training.
- **Search weakens a good policy:** check value sign/calibration, complete-turn
  boundaries, hidden-information leakage, action truncation, chance variance and
  posterior support in that order. Keep policy-only available.
- **OTS works, CTS fails:** diagnose beliefs and information sets; do not hide
  a perfect-information model behind the CTS label.
- **Internal strength is good, external strength poor:** evaluate sim-to-reference
  errors, unseen families, imputed spreads, preview/team selection and observation
  transfer before assuming that a larger network is the answer.

## 8. First work package for the receiving agent

Complete **P0–P2** as the first coherent implementation package:

1. Record a clean task inventory and rerun the focused search/action/fork tests.
2. Create the resolved experiment/engine/corpus schema and small fixture corpus.
3. Extend the reference bridge to structured, own-perspective observations and
   complete decision-boundary handling through pivots/replacements.
4. Add semantic action/phase contracts and round-trip/no-leakage tests.
5. Run complete games, retain reproducible failing fixtures, and benchmark the
   structured reference path with clearly defined counters.
6. Deliver the phase report plus the measured P3 backend specification. Proceed
   to P3 if within the user's assigned scope; do not spend the whole task writing
   a Rust engine before these reference contracts exist.

This package deliberately attacks the remaining prerequisites. Reimplementing
the already tested matrix solver or making another superficial plan does not
advance the performance objective.

## 9. Handoff prompt

Copy this into the next agent's request, adding any desired local/cloud compute
budget or phase scope:

> Work in C:\Projects\Fun\PokemonChampBot. Implement
> docs/SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md to pursue the playing strength
> of mikumiku37, using docs/SELF_PLAY_REPLICATION.md as the source dossier. Read
> AGENTS.md and docs/AGENT_HANDOFF.md first. Preserve unrelated uncommitted work
> and existing helper/live behavior. Use the PokemonChampBot Python environment
> and config/regulation.py as the single regulation switch. Start with the P0–P2
> work package and follow the evidence gates in order; continue implementation
> within my assigned scope rather than stopping at another plan. Distinguish
> disclosed author details from project defaults, and do not call the existing
> search foundation a performance replication. Deliver executable code, targeted
> tests, exact run manifests, measured throughput/strength reports and a clear
> continuation record. Do not infer a paid compute budget or start public ladder
> play, live deployment or emulator input from this handoff alone.

## 10. Completion checklist

- [ ] P0: baseline, hardware and actual simulator identity recorded.
- [ ] P1: legal diverse corpus, imputation provenance and sealed family splits.
- [ ] P2: complete reference decisions, knowledge boundaries and action parity.
- [ ] P3: supported fast mechanics, differential coverage and measured throughput.
- [ ] P4: from-scratch actor/value/preview with validated joint probabilities.
- [ ] P5: terminal-only PPO, correct player trajectories and exact resume contract.
- [ ] P6: stable league training with measured improvements and budget accounting.
- [ ] P7: calibrated, complete-turn, information-aware search with latency limits.
- [ ] P8: sealed strength report, required controls and disclosed uncertainty.
- [ ] P9: external-strength evidence or explicit unavailability; optional shadow
  adapter separately validated.

Do not mark a box complete because its file exists. Link the passing evidence
and exact artifact. Close the project only with a truthful account of engineering,
internal-strength and external-performance results.
