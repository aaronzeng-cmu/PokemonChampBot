# Regulation MC league self-play

League self-play is the online policy-improvement stage after the historical
Policy V2b behavior-cloning work. The current controlled diagnostic starts from
the recovered typed V3a actor. It does not replace the sealed BC measurement
workflow: the BC validation split measures imitation quality, while the league
measures whether an RL candidate wins against frozen policies and exploiters.

## Population

The tracked seed is `config/league/reg_mb_league.json`. Its initial population
contains:

- the preferred V2b BC checkpoint on the fixed mirror team (the parent);
- the same frozen BC policy on the Regulation MC opponent team pool;
- MaxDamage on the opponent pool as a tactical exploiter;
- a random legal policy on the opponent pool as a regression guardrail.

At every snapshot interval, training freezes the current PPO policy and appends
it as a historical mirror opponent. The tracked seed is never modified. The
mutable population is `models/league/manifest.json`, and checkpoint artifacts
live below `models/league/`.

Each battle samples exactly one opponent. The default PFSP sampler retains every
member with a nonzero floor but puts more probability on opponents the current
candidate loses to. Results are stored per candidate and opponent in
`models/league/payoffs.json`.

League training alternates which player initiates each battle, so the learner is
trained evenly through the p1 and p2 protocol perspectives. It defaults to a
model-independent coverage preview: a stable battle-tag hash selects and orders
four of six slots, giving every roster member training exposure without coupling
battle learning to the preview model. `--preview-mode fixed` reproduces historical
`/team 1234`; pass `--preview-mode model` only for an explicit learned-preview
experiment.

Protocol battle-log capture must remain enabled for every learned player. It is
part of the authoritative observation and legality-mask construction; treating
it as optional logging makes the fallback encoder expose different actions and
creates an asymmetric league.

New runs default to the Champions live learner team at
`teams/champions_live_team.txt`. `--team` overrides it per run. The candidate
sidecar records the resolved team path and SHA-256, and evaluation recovers that
binding automatically. This preserves old candidates: metadata-free V5 still
uses the historical `TEAM_PATH` fallback.

The Showdown live-team export exactly matches known species, abilities, items,
move order, Mega item, and maximum HP. Nature and non-HP stat points are
role-based assumptions because `teams/champions_live_team.json` does not contain
them. Tera types remain unspecified. A real local Regulation MB battle validated
all six sets and the expected max HP values.

## Population self-play experiment (V3a, fixed opponent vs PFSP)

The next model-improvement experiment is defined by
`config/league/population_self_play_v1.json` and
`config/league/reg_mb_population_self_play_v1.json`. It starts a fresh PPO
actor whose Transformer trunk and autoregressive action heads are initialized
from the recovered typed V3a checkpoint. It never resumes the legacy V6
learner. The population contains the V3a parent, matched flat policy, V6 PPO,
V3a/matched team-pool exploiters, MaxDamage, two random guardrails, and
immutable learner snapshots.

The runner creates separate manifests/payoffs/checkpoints for every arm and
seed. `fixed_v3a` pins the V3a parent as the opponent; `pfsp_population` uses
the manifest's loss-prioritized sampler and incorporates snapshots as they are
frozen. Both arms use the same optimizer settings, 20,480 steps, preview mode,
turn/request caps, and three seeds. Holdout evaluation always uses the static
seed manifest and a separate payoff file, so training payoffs and snapshots
cannot leak into evaluation. The runner also propagates the recovered
checkpoint's typed vocabulary and mechanics contract to every training and
evaluation process; do not remove those flags when reproducing a run manually.

Validate the resolved paths and commands without starting Showdown:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_population_self_play_experiment.py `
  --config config/league/population_self_play_v1.json `
  --out-dir models/experiments/population_self_play_v1 `
  --device cuda --dry-run
```

When the local Showdown server is running, remove `--dry-run` to execute all
six training runs followed by the side-balanced frozen-holdout evaluations.
The runner records the simulator pin, population/config hashes, exact command
lines, candidate hashes, snapshot IDs, probe deltas, p1/p2 balance, forced-
switch/endgame slices, confidence intervals, turn-limit hits, and no-progress
violations in `population_self_play_plan.json`.

### Measurement and stabilization controls

League training now defaults to the typed V3a validation fixture:
`data/measurements/reg_mb_typed_v3/reports/v3a_validation_probes.json`.
Probe loading is a preflight requirement; a missing report, raw-log view, or
lineage hash stops training before Showdown starts.  Generate or refresh the
fixture with:

```powershell
python scripts/build_validation_probes.py `
  --manifest data/measurements/reg_mb_typed_v3/manifest.json `
  --source reg_mb_typed_v3 --raw-logs data/raw_logs/reg_mb `
  --count 24 `
  --out data/measurements/reg_mb_typed_v3/reports/v3a_validation_probes.json
```

Every fresh run saves `<candidate>_init.zip` before learning and records a
zero-update parity report beside it.  A fresh PPO initializer must exactly
match its V3a parent on the fixed probes.  Resumed checkpoints are labeled as
non-fresh and are not subjected to that initializer gate.

The population runner materializes one holdout schedule per seed under
`holdout_schedules/`; it includes pool team exports, stable per-member policy
seeds, and the alternating challenger orientation.  Pass that schedule to an
ad-hoc evaluator with `--schedule path\to\seed.json` to reproduce the same
team/orientation draws across arms.  Reports separate substantive opponents
from random guardrails.  Orientation promotion uses the aggregate p1/p2
difference; the noisier maximum member slice remains diagnostic only.

The evaluator reports two independent reliability diagnostics:
`no_progress_violations` is the legacy action-name check, while
`state_cycle_violations` is based on repeated observable state fingerprints.
Repeated states and wall-clock/turn limits remain promotion failures, but a
Protect or setup action is not penalized solely because it is non-damaging.

For the fixed-V3a PPO diagnostic, use the reproducible config below. It opts
into critic warm-up, a smaller actor step, a frozen-BC KL anchor, and explicit
cycle/timeout handling; all controls are recorded in the candidate sidecar and
TensorBoard:

```powershell
conda run --no-capture-output -n PokemonChampBot `
  python scripts/run_population_self_play_experiment.py `
  --config config/league/population_self_play_fixed_v3a_stabilized_v1.json `
  --out-dir models/experiments/population_self_play_fixed_v3a_stabilized_v1 `
  --device cuda --dry-run
```

The stabilized config keeps `legacy_dense` as the matched control. Once that
arm retains V3a, run the identical terminal-potential arm from
`config/league/population_self_play_fixed_v3a_terminal_potential_v1.json`, or
use `--reward-mode terminal_potential` to override only the objective while
retaining the rest of a config's reward signature. The override is recorded in
the experiment plan.

For the corrected 10,240-step reward screen, use the matched configs
`population_self_play_fixed_v3a_critic_v2_legacy_10240.json` and
`population_self_play_fixed_v3a_critic_v2_terminal_10240.json`. They use the
same seeds, schedules, actor settings, a two-update critic warm-up, a 10x
critic rate, two value-only passes, adaptive anchor budget, and best-probe
checkpoint restoration. Run them into separate output directories:

```powershell
python scripts/run_population_self_play_experiment.py `
  --config config/league/population_self_play_fixed_v3a_critic_v2_legacy_10240.json `
  --out-dir models/experiments/population_self_play_fixed_v3a_critic_v2_legacy_10240 `
  --device cuda

python scripts/run_population_self_play_experiment.py `
  --config config/league/population_self_play_fixed_v3a_critic_v2_terminal_10240.json `
  --out-dir models/experiments/population_self_play_fixed_v3a_critic_v2_terminal_10240 `
  --device cuda
```

To remove schedule variance from the earlier 20,480-step run, evaluate its
initializer, 10,240 snapshot, and final candidate on every materialized
schedule and score the complete typed-MB validation split:

```powershell
python scripts/evaluate_self_play_checkpoints.py `
  --run-dir models/experiments/population_self_play_fixed_v3a_stabilized_v1 `
  --out-dir models/experiments/population_self_play_fixed_v3a_stabilized_v1/cross_schedule_evaluation_v2 `
  --device cuda
```

The standalone full-split evaluator is
`scripts/evaluate_ppo_measurement.py`; it reports deployed masked joint and
slot accuracy, legality, log-probability, and entropy over all typed-MB
validation rows. It reparses the exact source replays to reconstruct independent
normal-turn legality masks, while retaining the authoritative stored pre-choice
masks for partial forced-switch rows. Pass the matching raw-log root with
`--raw-logs` when it is not `data/raw_logs/reg_mb`. Reports produced before the
2026-08-29 correction reused the logged slot-A choice when masking slot B and
are not authoritative deployment-accuracy evidence; rerun them before making a
checkpoint comparison. Action-name no-progress remains a diagnostic in both
evaluators; exact observable cycles, timeouts, turn limits, and same-turn loops
remain hard failures.

An arm is eligible for extension only when it beats both the V3a parent and
MaxDamage, has a positive overall confidence bound, a complete holdout with no
turn-limit, same-turn, wall-clock, or no-progress violations, bounded p1/p2
asymmetry, adequate forced-switch and endgame scores, and no catastrophic
BC-probe regression. Training payoffs are never used as holdout evidence. Only
a consistently positive 20,480-step arm should be extended to 100k steps; its
trajectories can then seed the later counterfactual-Q collection.

## Prerequisite

Start the repo's local Pokémon Showdown server as described in
[`setup_showdown.md`](../setup_showdown.md). Commands below use the required
conda environment:

```powershell
conda activate PokemonChampBot
cd C:\Projects\Fun\PokemonChampBot
```

## Smoke run

Use a unique candidate ID for a new experiment. Keep the same ID only when
resuming that exact experiment, because its training payoffs drive PFSP.

```powershell
python scripts/train_league.py `
  --candidate-id v2b_league_smoke_01 `
  --timesteps 4096 `
  --snapshot-freq 2048 `
  --save-path models/league/v2b_league_smoke_01
```

The first run copies the tracked seed to `models/league/manifest.json`.
Subsequent runs reuse its historical snapshots. To start a genuinely independent
league, pass separate `--manifest`, `--payoffs`, and `--snapshot-dir` paths.

## Live-team V6 canary

Do not resume V5: its learner roster is different. Start V6 from the V2b BC
parent with fully isolated mutable artifacts:

```powershell
python scripts/train_league.py `
  --candidate-id v2b_league_06 `
  --team teams/champions_live_team.txt `
  --timesteps 20480 `
  --snapshot-freq 10240 `
  --manifest models/league/runs/v2b_league_06/manifest.json `
  --seed-manifest config/league/reg_mb_league.json `
  --payoffs models/league/runs/v2b_league_06/payoffs.json `
  --snapshot-dir models/league/runs/v2b_league_06/snapshots `
  --probe-dir models/league/runs/v2b_league_06/probes `
  --tensorboard-log logs/tensorboard/league_ppo/v2b_league_06 `
  --save-path models/league/runs/v2b_league_06/candidate
```

After it finishes, first run a 20-battle side-balanced parent canary with
model-independent coverage preview before any larger gauntlet:

```powershell
python scripts/evaluate_league.py `
  models/league/runs/v2b_league_06/candidate.zip `
  --manifest models/league/runs/v2b_league_06/manifest.json `
  --payoffs models/league/runs/v2b_league_06/eval_payoffs.json `
  --candidate-id v2b_league_06_parent_canary `
  --member-id bc_v2b_parent `
  --battles-per-member 20 `
  --side-balanced --preview-mode coverage
```

### V6 result and live-canary handoff

V6 completed on 2026-08-24. Because the initial 20-game parent checks were both
10-10, each parent estimate was extended to 100 games before the full gauntlet.
The final deterministic, side-balanced results passed both required simulator
gates:

- coverage preview: 60.5% overall over 220 recorded games, including 68-52
  (56.7%) against the BC parent;
- learned preview: 61.4% overall over 220 recorded games, including 76-44
  (63.3%) against the BC parent;
- both modes: 0 turn-limit hits in the final full-gauntlet batch;
- checkpoint-bound deployment parity: 136/136 exact saved live decisions.

The immutable live-canary checkpoint is:

```text
models/league/promoted/reg_mb_v2b_league_06_live_canary.zip
```

Its SHA-256 is
`5d05c8d665632844518031d81252ca0e5d3fbd7a42900c9ae1d55fe598b7dbde`.
This is promoted within the simulator league only; it does not replace the
current Champions production checkpoint. First run a manually controlled shadow
battle (omit `--live`) and compare its decisions, then enable taps for a bounded
five-battle live canary:

```powershell
python -m src.cv_bridge.shadow_loop `
  --format doubles `
  --team teams/champions_live_team.json `
  --model-path models/league/promoted/reg_mb_v2b_league_06_live_canary.zip `
  --preview-model-path models/preview_model.pt `
  --deploy --max-battles 1 --poll 0.15

python -m src.cv_bridge.shadow_loop `
  --format doubles --live `
  --team teams/champions_live_team.json `
  --model-path models/league/promoted/reg_mb_v2b_league_06_live_canary.zip `
  --preview-model-path models/preview_model.pt `
  --deploy --max-battles 5 --poll 0.15
```

Promotion evidence is retained in
`models/league/runs/v2b_league_06/v2b_league_06_parent_canary_evaluation.json`,
`models/league/runs/v2b_league_06/v2b_league_06_model_preview_canary_evaluation.json`,
and `logs/eval/pipeline_alignment/20260824_v6_promotion.json`.

## Main run and resume

Use a staged 100k run before committing to the full 500k budget. On an RTX 4080
SUPER, the vectorized conditioned-action distribution keeps PPO updates on the
GPU without changing the rollout, objective, minibatch schedule, or league
sampling behavior. Keep the initial experiment at the default batch size so its
learning behavior remains comparable to the smoke run.

```powershell
python scripts/train_league.py `
  --candidate-id v2b_league_01 `
  --timesteps 100000 `
  --snapshot-freq 50000 `
  --save-path models/league/v2b_league_01

python scripts/train_league.py `
  --candidate-id v2b_league_01 `
  --resume models/league/v2b_league_01.zip `
  --timesteps 100000 `
  --save-path models/league/v2b_league_01
```

On resume, `--timesteps` means additional timesteps. Training outcomes are
intentionally used for opponent sampling only; they do not grant promotion.
Evaluate the first 100k stage before allocating the next tranche.

## Real-time monitoring

For the current process, launch TensorBoard in another terminal:

```powershell
conda activate PokemonChampBot
cd C:\Projects\Fun\PokemonChampBot
tensorboard --logdir logs\tensorboard\league_ppo --port 6006
```

Open `http://localhost:6006`. `league/*` shows cumulative training score by
opponent, `league_role/*` shows cumulative p1/p2 episode counts and scores, while
`train/*`, `rollout/*`, and `time/fps` show PPO health and throughput. The p1 and
p2 counts should differ by at most one. Training payoff is adaptive and
stochastic, so it is not validation.

New runs also score 12 fixed, balanced MB validation decisions after every PPO
update. TensorBoard exposes `validation_probe/*`, including expert slot/joint
agreement, legality, selected-action probability, entropy, and agreement with
the policy at the start of the run. The human-readable current decisions are:

```text
models/league/probes/<candidate-id>/latest.json
```

`history.jsonl` in the same directory preserves every update. For isolated runs,
the probe root follows that run's configured probe directory (for example,
`models/league/runs/v2b_league_05/probes/v2b_league_05/`). These probes are
inspection-only drift diagnostics and must not become training examples or a
promotion gate. A saved checkpoint can be inspected manually with:

```powershell
python scripts/evaluate_rl_probes.py models/league/snapshots/v2b_league_01_steps_50000.zip
```

Fresh runs use `target_kl=0.03` to stop individual PPO epochs early when an
update moves too far from the behavior-cloned policy. This is especially useful
at the beginning of training; monitor `train/approx_kl` and validation-probe
agreement together rather than interpreting reward alone.

## Deterministic evaluation and promotion

Evaluate a frozen candidate against every member. The default is 20 battles per
member, matching the manifest's minimum coverage gate. Promotion-quality runs
should use an even battle count with `--side-balanced`; this alternates which
player initiates the challenge and records both orientations separately. The
evaluator defaults to symmetric direct-player execution, matching live RL
inference on both sides. `--execution-mode gym` is retained only for bridge
diagnostics and must not be used for promotion decisions:

```powershell
python scripts/evaluate_league.py models/league/v2b_league_01.zip `
  --candidate-id v2b_league_01_eval `
  --battles-per-member 100 `
  --side-balanced
```

The evaluator writes `models/league/v2b_league_01_eval_evaluation.json`. A pass
currently requires all of the following:

- at least 20 deterministic battles against every population member;
- at least 55% score against the parent;
- at least 50% score against every guardrail;
- at least 50% aggregate score across the league.

Deterministic evaluation defaults to a 100-turn ceiling. A candidate that reaches
the ceiling forfeits, and the report increments `turn_limit_hits`; this treats
non-progress loops as failures and prevents them from holding the terminal until
Showdown's much larger auto-tie limit.

Evaluation also records `max_consecutive_non_progress_turns` for every battle.
A joint decision is conservatively non-progressing only when every non-pass slot
uses Protect, setup, healing, or redirection/support. More than four consecutive
such decisions fails promotion even if the win-rate gates pass; override the
diagnostic threshold only for an explicitly documented experiment with
`--max-consecutive-no-progress N`.

For a fast diagnostic against one population member, repeat `--member-id` as
needed. This is useful for canary checks, but a partial gauntlet necessarily
fails the population coverage gate:

```powershell
python scripts/evaluate_league.py models/league/candidate.zip `
  --manifest models/league/manifest.json `
  --member-id bc_v2b_parent `
  --battles-per-member 20 `
  --side-balanced
```

Promotion evaluation remains deterministic. `--stochastic-actions` is a seeded
diagnostic that samples the candidate policy as PPO does during rollout; use it
to investigate a training/evaluation discrepancy, never as a promotion pass.
Use `--preview-mode coverage` for the battle-policy gate matching league training,
then repeat a passing candidate with the default learned preview before any live
promotion decision.

Draws count as half a win. The evaluator only copies a model into a promoted
location when both the gates pass and `--promote-to` is explicit:

```powershell
python scripts/evaluate_league.py models/league/v2b_league_01.zip `
  --candidate-id v2b_league_01_eval `
  --battles-per-member 100 `
  --side-balanced `
  --promote-to models/league/promoted/reg_mb_policy
```

Promotion within this league is not sufficient to replace the Champions live
checkpoint. A promoted PPO candidate still needs the established Showdown
inference/alignment checks and a bounded live shadow comparison before deployment.
Champions deployment accepts either a BC `.pt` checkpoint or a PPO `.zip`
checkpoint through the same `--model` argument.

For a low-level inference check, `scripts/audit_clean_rl_direct_parity.py` loads
the candidate twice and verifies that both instances choose the same action for
every identical observation/mask packet. It fixes both preview orders during the
mirror battle so preview variance cannot masquerade as an execution mismatch.

## Design constraints

- League members are immutable. Never point a historical member at a checkpoint
  path that training continues to overwrite.
- Historical PPO policies use the mirror team because the PPO learner is tied to
  the fixed agent roster. The BC and heuristic exploiters use the broader team
  pool to retain matchup diversity.
- The PPO policy now preserves Policy V2b's `P(a1 | a0)` decoder. Slot B is
  conditioned on the sampled slot-A action during sampling, log-probability, and
  entropy calculation; legality is still applied sequentially. Deterministic
  validation and deployment enumerate legal pairs and choose normalized global
  joint MAP, matching the BC decoder exactly.
- V5's historical learner team differs from `teams/champions_live_team.json` and
  remains ineligible for live promotion. V6+ defaults to the behavior-matched
  live-team Showdown export. See `docs/pipeline_alignment_audit.md`.
- Keep evaluation payoffs separate from stochastic training payoffs. The default
  evaluator uses `models/league/eval_payoffs.json` for that reason.
- Never run two training jobs against the same manifest/payoff paths. Concurrent
  writers mix results and can overwrite checkpoints. Independent experiments
  need separate `--manifest`, `--payoffs`, `--snapshot-dir`, and `--save-path`.
