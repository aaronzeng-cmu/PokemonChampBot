# Self-play VGC replication: evidence and implementation

**October research snapshot.** Pikapro has since published the reference bot's
simulator. For the tested release, current policy and next build, see the
[November review](selfplay/BUILD_PLAN.md).

Research snapshot: **2026-10-10**. Primary target: **mikumiku37**. This is an
independent implementation from public descriptions, not access to the authors'
private engines or weights. The first offline search foundation is implemented;
the fast simulator, new training run, and playing-strength replication are not.

For the executable phase-by-phase handoff, see the
[performance replication implementation plan](SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md).
This document remains the source dossier and record of the first milestone.

## Source coverage

Read all pages, extracted all posts, and read all 26 posts by the three authors:

- [mikumiku37](https://www.smogon.com/forums/threads/3789199/): 1 page, 19 posts;
  Shao's posts **1, 3, 19**.
- [Jaxcalibur](https://www.smogon.com/forums/threads/3787537/): 6 pages, 127 posts;
  jaxcalibur_author's posts **1, 19, 20, 54, 55, 56, 69, 70, 71, 76, 93, 94,
  95, 98, 102, 114, 117**.
- [Nessie123](https://www.smogon.com/forums/threads/3789213/): 3 pages, 56 posts;
  nessie_dev's posts **1, 9, 17, 20, 24, 34**.

The [source manifest](research/vgc_bot_sources_2026-10-10.json) records per-page
URLs, downloaded HTML hashes, post counts, and author-post permalinks. Full
downloads are local scratch files in ignored `tmp/`, not vendored forum content.
The browser could read the first thread; local public HTTP downloads were used
after subsequent browser calls stalled. This is a dated snapshot, not a claim
about later replies or releases.

Relevant linked material inspected: the full
[Jaxcalibur technical write-up](https://jaxcalibur.github.io/), its
[self-play species statistics](https://jaxcalibur.github.io/win_rates/), the
[annotated replay collection](https://jaxcalibur.github.io/replays/) and one
[88-turn annotated game](https://jaxcalibur.github.io/replays/battle-gen9randombattle-2692834507.html),
[Foul Play](https://github.com/pmariglia/foul-play),
[poke-engine](https://github.com/pmariglia/poke-engine),
[poke-env](https://github.com/hsahovic/poke-env), and
[Metamon](https://github.com/UT-Austin-RPL/metamon).
The linked [regret-matching tutorial](https://modelai.gettysburg.edu/2013/cfr/cfr.pdf),
[PPO paper](https://arxiv.org/abs/1707.06347), and
[GAE paper](https://arxiv.org/abs/1506.02438) provide algorithmic background.

The community-linked Substack game-theory essay could not be fetched; no
implementation decision relies on it. Community policy threads, member links,
social links, and exhibition scheduling are not algorithm specifications.
Individual replay links are examples of behavior, not training code. No
separate technical write-up or downloadable implementation was linked in the
reviewed Shao/Nessie author posts.

## What the authors actually disclosed

### Primary target: mikumiku37

[Opening post](https://www.smogon.com/forums/threads/3789199/post-11151515):
8.7M-parameter transformer; PPO from scratch; terminal-only rewards; no human
replay training; approximately 1,260 public tournament teams with some imputed
spreads. Observation is own-perspective game state plus static dex data,
without damage-calculator features, usage priors, or a speed resolver. Training
does not use search. Reported run: about 330M games in 48.3 hours on one RTX 5090.
Reported policy peak 1747 and search peak 1857 are different ladder samples,
not a controlled 110-Elo causal estimate.

[RNG correction](https://www.smogon.com/forums/threads/3789199/post-11151602):
four search seeds produced unstable decisions; changed to 16, with 64–128
suggested as preferable. Do not conflate **hidden-state worlds** with **chance
seeds per cell**.

[Detailed follow-up](https://www.smogon.com/forums/threads/3789199/post-11157570):
each action includes a target; predict the first slot then condition the second
on it through a pair term, with joint legality. Apply both players' actions in
the engine; evaluate next-turn states; average multiple chance seeds and worlds;
solve using regret matching with a worst-case/expected-value blend. About half
of training games use the current policy; the rest use hard historical snapshots
via PFSP-like weighting. No clean league ablation was run. Selective endgame
deepening showed about 51.4% on endgame starts and was judged not worth its cost.
The Rust engine reportedly runs about 7k random battles/second/core; training
uses 8,192 parallel battles × 32 steps (~262k samples/update), collecting about
100k steps/second including inference. PPO updates consume ~70% of wall time.
The same reply reports a fixed Perish search bug and newly optional OTS in Bo1.

Unknown: exact tokenization, layer widths, optimizer/learning schedule, PPO
epochs/minibatches/clipping/GAE settings, auxiliary heads, value scaling,
preview policy, world posterior, hidden-information protections, blend formula,
and snapshot cadence. The initial 16-world, top-8×top-8 description and later
averaging explanation do not fully specify information-set semantics. Neither
the Rust engine nor weights are public in the reviewed material.

### Jaxcalibur: useful foundations and cautions

The [write-up](https://jaxcalibur.github.io/) describes an 8.5M transformer with
typed tokens, pre-RMSNorm, position-specific MLPs, action/value and hidden-set
prediction heads. Unlike Shao's model, it includes damage/matchup features.
Training uses PPO/GAE, undiscounted win/loss rewards, entropy and zero-avoiding
regularization, without search. Its vectorized JAX simulator executes fixed
computation graphs on GPU. Search uses modified pUCT with positive-regret/prior
sampling, chance resampling, 32 hidden worlds, 20,480 trajectories, and depth
four (usually two turns). Root information sharing and surprise-triggered
opponent search truncation address hidden-information leakage. These singles
details are not a VGC action or mechanics specification.

[Post 54](https://www.smogon.com/forums/threads/3787537/post-11115885) confirms
that spectator information and side mirroring matter for evaluation.
[Post 55](https://www.smogon.com/forums/threads/3787537/post-11115905) reports
hundreds of simulator tests plus mismatch logging, roughly 30 remaining engine
inaccuracies, and approximately 3× training efficiency from predicting the
opponent's next action. It also specifies matchup selection and disabling search
when only one or two opposing Pokémon are revealed.
[Post 69](https://www.smogon.com/forums/threads/3787537/post-11118287) identifies
independent hidden-set predictions as a weakness: plausible marginals can make
implausible combined sets. Larger networks may be preferable at larger budgets.
[Post 94](https://www.smogon.com/forums/threads/3787537/post-11129996) gives a
batch size of 2,048 for self-play and training, chosen for utilization.

Other author replies cover the smaller randbats mechanics scope, analysis-tool
intent, a repeated-Stealth-Rock bug, exhibition scheduling, stronger replacement
weights (117–83 against the old version), annotated replays, and a crash in a
lost position. [Post 95](https://www.smogon.com/forums/threads/3787537/post-11130024)
confirms no code/weights release. None supplies missing doubles implementation.

### Nessie: a different sample-efficiency strategy

[Opening post](https://www.smogon.com/forums/threads/3789213/post-11151819):
~1.5M evaluator, ~375k search-guided self-play games, ~20 local M4 Mac Mini hours
plus $120 cloud compute. Training exposes stat points and brought rosters;
the ladder adapter handles hidden information only crudely. Search combines
double-oracle action discovery, probability-weighted chance branches, matrix
equilibria, and selective refinement prioritized roughly by squared reach
probability × evaluator entropy. Auxiliary future-state predictions and
mutated teams improve diversity. These disclosures support an alternative
research arm, not interchangeable hyperparameters for Shao's PPO pipeline.

[Post 9](https://www.smogon.com/forums/threads/3789213/post-11152472) explicitly
withholds further technical detail, distinguishes the independent projects,
and says ladder games did not train the bots. Posts 17, 20, 24, and 34 discuss
release/detection concerns; post 24 reports small equilibrium support in its
doubles positions. This is not evidence that a top-eight truncation always
contains every important best response.

### External projects

Foul Play advertises singles support; its Rust poke-engine is a mechanics/search
reference, **not a verified Champions doubles replacement**. Metamon supplies
open RL infrastructure and datasets, chiefly for singles formats; its backend
versioning discussion reinforces our existing observation/checkpoint contract.
Neither establishes that our current simulator bottleneck can be removed by
installing a ready-made compatible package. Their code was inspected at README
level only; no upstream implementation was copied or installed.

## Mapping this onto our repository

Reuse these components where their contracts fit:

- `src/core/model/transformer_bot.py`: state transformer and optional conditional
  second-slot policy. Conditioning is already implemented; it is not evidence
  that our architecture exactly matches Shao's unpublished pair term.
- `src/doubles/battle/joint_action_scorer.py`: normalized autoregressive ranking
  of legal complete action pairs, suitable for producing candidate rows.
- `src/doubles/battle/move_order.py`: joint restrictions, including switches and
  Mega usage. Never form a Cartesian product of independently legal slots and
  assume every pair is legal.
- `src/doubles/rl/league.py`: snapshots, payoff records, PFSP-like sampler and
  evaluation gates. Its current population is not a 50% current-policy sampler.
- `src/doubles/rl/state_fork_collector.py` and
  `scripts/showdown_state_fork_bridge.js`: snapshot/restore/reseed reference
  engine access without a Showdown server or ladder connection.
- Team provenance/splits, side-balanced holdouts, observation contracts and
  direct-reader adapters remain valuable for eventual transfer.

Gaps that change the recipe:

- `bounded_lookahead.py` reranks immediate-damage estimates. It does not build a
  two-player successor-state payoff matrix.
- Existing rewards include dense/potential shaping. `terminal_potential` is
  **not** terminal-only PPO. A reproduction arm must explicitly remove shaping,
  handle censoring and distinguish terminal results from request/turn caps.
- Existing BC checkpoints and PPO critics are not proven calibrated terminal
  win-value estimators for this search. Do not simply plug in an arbitrary
  critic or train from scratch with BC anchors still enabled.
- `(39,25)` observation compatibility alone does not supply all disclosed static
  dex features or adequate persistent hidden-information state. A richer encoder
  needs its own version and a deliberate live adapter.
- The helper's accurate damage worker is not a full-turn fast simulator. Damage
  calls alone omit action order, redirection, switching, faint/replacement,
  Perish, field effects, PP, and other state transitions.

## Implemented first milestone

`matrix_game.py` supplies average regret matching with certified best-response
bounds for the supplied zero-sum matrix. Both sides update simultaneously;
average policies are returned. A maximum-iteration exit is explicitly distinct
from convergence. The certificate covers only the supplied matrix: it cannot
certify omitted actions, belief quality, chance error, or critic accuracy.

Default is pure minimax. An optional **project-designed**, explicit blend solves
`B = alpha*A + (1-alpha)*(A @ opponent_prior)[:,None]`. This maximizes a mixture
of worst-case value and expected value against a fixed opponent prior. The
coefficient is not guessed from the author; callers must provide the prior for
a blend. Original-game and transformed-objective gaps remain separate.

`simultaneous_search.py` evaluates caller-supplied complete joint-action rows
and columns over weighted worlds and separate chance draws, in bounded batches.
Sibling cells share random seeds to reduce comparison noise. Each payoff is
averaged **before** solving one root game. Seeds, weights, counts, conditional
RNG standard errors, and a method to sample the mixed strategy are returned.
The standard error holds sampled worlds fixed and says nothing about posterior
or model error. Work budgets fail before simulation; invalid/missing values fail
the whole result. A 16-world × 8×8 × 16-seed job costs **16,384 transitions**;
64 seeds cost **65,536**, before value inference. These are derived counts, not
measured latency estimates.

`showdown_matrix_evaluator.py` steps the real existing local bridge, restores the
world before every job and the caller's original battle even on errors. Exact
terminal outcomes override critic values. A mandatory observation projector
stands between full simulator state and batched value inference. The caller
must prove the projector masks hidden information; accepting a callable is not
itself a leakage proof.

Current scope: ordinary simultaneous move roots reaching the next ordinary
move boundary or termination. Forced replacements/pivots abort explicitly.
Rows/columns must have identical semantics and legality across worlds. Hidden
opponent types with different legal replies require an information-set-aware
extension; this prototype must not be presented as a complete CTS solver.
No candidate-policy adapter, belief sampler, trained value model, PPO trainer,
live integration, or performance claim is supplied by this first milestone.

Run in the required conda environment:

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -m pytest `
  tests/test_simultaneous_search.py -q -p no:cacheprovider `
  --basetemp tmp/mikumiku-search-tests
```

The real engine test uses `REGULATION.doubles_format` and configured
`SHOWDOWN_DIR`; it skips only if Node or compiled local Showdown is unavailable.
Its constant critic is deliberately synthetic and proves plumbing, not strength.
This machine's poke-env import can stall under the sandbox's local socket
restrictions; run the offline suite outside that restriction when necessary.

Validation on 2026-10-10: **69 passed in 3.77 s**, zero failures/skips, in
`PokemonChampBot` (Python 3.11). This is 41 new search checks plus the existing
joint-action scorer, joint-slot mask and state-fork collector checks. Real local
Node/Showdown executed, including both root perspectives and restoration after
illegal actions. Synthetic checks cover terminal overrides, unfinished/pivot
boundaries, invalid critic outputs, and a linear-program equilibrium reference.
The initial sandboxed run stalled during import and was stopped; the completed
offline regression run used the documented outside-sandbox workaround.

## Ordered replication work

1. **Reference environment and measurement.** Implement full-turn continuation
   through pivots/forced replacements, preview and terminal boundaries. Add a
   typed structured observation export and full joint legality. Pin actual
   simulator source/build hashes and team corpus. Benchmark stepping, cloning,
   encoding, policy inference, and training separately, using games/second and
   decision-steps/second as distinct quantities. The bridge is the correctness
   oracle, not a proposed 330M-game training backend.
2. **Fast doubles engine.** Prefer a Rust CPU prototype behind a batch interface
   to mirror Shao's split; choose implementation after a measured vertical slice.
   Do not port the entire game blindly. Define the supported current-regulation
   mechanic set from a validated corpus. Differentially test complete transitions
   against pinned Showdown with explicit RNG/chance alignment. Cover spread
   damage, targets/redirection, Protect chains, Fake Out, speed ties, Trick Room,
   Tailwind, weather/terrain, Mega changes, switches/pivots, abilities/items,
   faints/replacements and Perish before trusting training. Keep unsupported
   mechanics explicit; never approximate silently. A JAX engine is an alternative,
   not a requirement inferred from Jaxcalibur's success.
3. **Own-perspective actor/value model.** Build typed Pokémon/move/field/history
   plus static dex features; conditional legal joint actions; terminal value and
   opponent-next-action heads. Auxiliary opponent prediction is a sensible
   Jaxcalibur-inspired ablation, not a disclosed Shao component. Train preview
   bring-four and ordered leads. Keep simulator truth out of actor inputs; OTS
   does not reveal spreads or brought reserves. Label imputed stats as assumptions.
4. **Terminal-only PPO and population.** New experiment family from scratch,
   with 50% current and 50% historical PFSP-style opponents as an initial recipe.
   Scale parallelism to measured local hardware rather than copying 8,192 blindly.
   Log true games, steps, truncations, throughput, GPU utilization, value
   calibration, entropy, legal probability and held-out results. Isolate any
   zero-avoidance/auxiliary-loss coefficients as our choices. Separate truncation
   bootstraps from wins/losses; avoid recurrent reset/history leakage. Compare
   pure self-play to league sampling and terminal-only to the old shaped baseline.
5. **Policy/value search integration.** Rank legal pairs for both perspectives,
   create evidence-consistent joint set/roster worlds, model opponent knowledge,
   and define opponent types whose legal actions differ. Add boundary continuations
   and calibrated leaf inference. Compare policy-only with 8×8 one-turn search;
   sweep world count and RNG count independently (16/64/128 chance seeds), inspect
   omitted-action best responses and record action coverage. Avoid per-world
   strategy fusion or granting the opponent our private set. Consider adaptive
   action expansion before deeper search.
6. **Controlled strength evaluation, then transfer.** Frozen teams grouped by
   source/family with sealed holdouts, matched random schedules, p1/p2 balance,
   several training seeds, uncertainty intervals and equal inference budgets.
   Include protect/setup, Perish, weather, Trick Room, pivot and endgame slices.
   Compare against the current bot and frozen snapshots; do not infer human Elo
   from internal win rates. Only after measured gains adapt to replay/shadow
   inference and the existing canonical action contract.

Nessie's chance enumeration, double-oracle expansion, auxiliary future heads,
and reach/entropy deepening belong in later ablations. Its perfect-information
training assumptions must stay explicit. No expensive training run, ladder play,
emulator control, helper build, or live deployment was started here.
