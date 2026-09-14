# Regulation MB general-team corpus

The role-neutral scaffold is at `teams/reg_mb_general/`. Its purpose is to move
population learning beyond a single fixed learner roster: a training team may
appear on either side of a battle, while validation and holdout team families
remain unseen during optimization.

The authoritative format is `gen9championsvgc2026regmc`. The Worlds 2026
capture originated under Regulation MB; those teams remain legal in M-C.

See `teams/reg_mb_general/README.md` for the entry format and validation
commands. The corpus is now populated from the MetaVGC Worlds 2026 Regulation
MB collection. The source advertised 644 teams; the capture found 642 distinct
detail URLs and resolved 638 unique records. After omitting six exact export
duplicates and ten incomplete, ambiguous, or simulator-invalid records, the
playable corpus contains 622 pinned-Showdown-verified teams in 252 roster
families:

- train: 415 teams;
- validation: 103 teams;
- holdout: 104 teams.

The exact capture, capture report, validation report, and rejection report are
archived in `teams/reg_mb_general/sources/`. Whole six-species roster families
are kept in one split, and exact normalized Showdown exports are admitted only
once. This corpus does not change the fixed-team experiments already in
progress.

## Frozen split v2

The general-team bridge uses `teams/reg_mb_general_v2/manifest.json`. It keeps
every family in exactly one split while balancing both family and team counts:

- train: 415 teams / 168 families;
- validation: 104 teams / 42 families;
- holdout: 103 teams / 42 families.

The manifest SHA-256 is
`3c56b2a01a3d933ca19124a4dcd8395931b9911d8b61400c0fd0e63dd7f05a08`.
Schema 2 records the split targets and declares `family_first_sampling`. Do
not edit this manifest after an experiment begins; regenerate a new corpus ID
if the source or allocation changes. Rebuild it with:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/build_reg_mb_general_split_v2.py
```

Training with `scripts/train_league.py --team-corpus ... --team-split train`
uses `FamilyBalancedTeamScheduler`: a family is selected before a team variant,
learner and opponent counters are separate, p1/p2 alternates each episode, and
same-family mirrors are rejected by default. Each completed episode is written
to the configured `--rollout-metadata` JSONL with both team/family hashes,
policy IDs/kinds, orientation, and rollout seed. General-team runs also pass
`--balance-opponent-policy-types`, which round-robins policy kinds and applies
PFSP weighting only within the selected kind; fixed-opponent arms are unchanged.

The general-team self-play recipe is recorded in
`config/league/population_self_play_general_team_v1.json`. It is intentionally
not a live deployment configuration. Before training, establish the no-learning
bridge baseline on validation families:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/evaluate_general_team_baseline.py `
  --corpus teams/reg_mb_general_v2/manifest.json `
  --split validation --battles 84 `
  --v3a models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --ppo-initializer models/experiments/population_self_play_fixed_v3a_critic_v2_terminal_10240_live_v2/fixed_v3a_critic_v2_terminal/seed_20260830/candidate_init.zip `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --out models/experiments/general_team_baseline_v1/baseline.json
```

Use `--dry-run` first if the local Showdown server is not running. The report
separates substantive opponents from random guardrails, reports family-macro
scores with learner-family bootstrap intervals, and records whether all 42
validation families appeared in both learner orientations. It also captures
the exact observation/mask packets from V3a-driven battles and evaluates the
zero-update PPO initializer on those packets (`packet_parity`). Separate
dynamic battles are not treated as proof of trajectory parity.

Before the baseline, exercise the real reset/update-team bridge with a short
no-learning canary (this never calls `learn`):

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_general_team_bridge_canary.py `
  --corpus teams/reg_mb_general_v2/manifest.json `
  --split validation --battles 8 `
  --checkpoint models/experiments/population_self_play_fixed_v3a_critic_v2_terminal_10240_live_v2/fixed_v3a_critic_v2_terminal/seed_20260830/candidate_init.zip `
  --v3a-model models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --dry-run
```

Remove `--dry-run` only when a local Showdown server is already running. The
canary binds the schedule seed to heuristic-policy and preview RNG and records
`showdown_rng: false`: poke-env's ordinary challenge protocol does not carry a
server seed, so this is not a claim of exact simulator trajectory replay.

The live own-team registry is intentionally separate from this corpus. Inspect
the selected contract before a CV session:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/validate_live_team_manifest.py `
  --manifest teams/live_team_manifest.json --team-id champions_live_clams
```

The current `champions_live_clams` entry remains a dated execution-regression
mirror until a separate current in-game profile/export is registered.

## Completed bridge and baseline gate (2026-08-30)

The real no-update bridge canary completed 8/8 Showdown battles in
`models/experiments/general_team_bridge_canary_v1/real_canary.json`. It called
`update_team()` for both players on every reset, exercised BC, MaxDamage, and
random policy strata, verified roster/mask/provenance bindings, and recorded no
timeouts, turn-limit hits, same-turn failures, or shutdown errors. Its seed
contract is explicit: policy and preview RNG are scheduled; the ordinary
poke-env challenge protocol does not control Showdown's server RNG.

The full validation baseline is
`models/experiments/general_team_baseline_v2/baseline_real.json`. It ran 504
battles (84 assignments × two candidates × three opponents), covered all 42
validation families in both learner orientations, and had no reliability
failures. Static packet parity was exact for 2,322/2,322 packets. V3a scored
67.06% overall, 55.36% against substantive opponents, and 90.48% against the
random guardrail; the zero-update PPO initializer scored 66.67%, 52.38%, and
95.24% respectively. The family-macro PPO-minus-V3a delta was −0.40 percentage
points with a 95% family bootstrap interval of approximately −4.76 to +4.76
points, so the initializer is not an improvement claim. The report's dynamic
trajectory comparison remains diagnostic; packet parity is the execution gate.
This baseline artifact was generated immediately before the final per-row
`rollout_seed_applied`/`seed_control` metadata patch; its schedule and rollout
seeds are still recorded, and future runs include those fields on every row.

The separate typed-MB reports
`models/experiments/general_team_baseline_v2/v3a_typed_mb_validation.json`,
`ppo_initializer_typed_mb_validation.json`, and
`v3a_typed_mb_joint_decoder.json` confirm the recovered V3a and initializer
use the same deployed decoder (22.98% joint top-1 on 10,829 validation rows).

After the baseline, one bounded critic-only run was completed with family-
balanced training teams and fixed V3a
(`models/experiments/general_team_critic_only_v1/candidate.json`). It covered 2,048 steps / 142
episodes, retained 12/12 initializer probe parity, and had no battle
reliability failures. The held-out packet diagnostic is
`general_team_critic_only_v1/heldout_critic.json`: battle explained variance
−0.044 and family explained variance −0.049, while actor packet parity remained
2,322/2,322. The value signal is therefore not credible yet; keep actor PPO,
PFSP, and the six-run general-team recipe parked. The diagnostic labels are
terminal battle-point proxies repeated over decision packets, not
counterfactual action returns.

For a future critic checkpoint, rerun the held-out check with:

```powershell
$env:POKEMON_TYPED_VOCAB = (Resolve-Path config/datasets/reg_mb_typed_vocab_v2.json)
$env:POKEMON_MECHANICS_ENCODING = "1"
conda run --no-capture-output -n PokemonChampBot python scripts/evaluate_critic_packets.py `
  --checkpoint models/experiments/general_team_critic_only_v1/candidate.zip `
  --baseline-report models/experiments/general_team_baseline_v2/baseline_real.json `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --device cuda `
  --out models/experiments/general_team_critic_only_v1/heldout_critic.json
```

After the bridge canary, a value-only diagnostic can reuse the family-balanced
training path without changing the actor:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/train_league.py `
  --seed-manifest config/league/reg_mb_population_self_play_v1.json `
  --manifest models/experiments/general_team_critic_only_v1/manifest.json `
  --payoffs models/experiments/general_team_critic_only_v1/payoffs.json `
  --candidate-id general_team_critic_only_s20260830 `
  --arm-label critic_only `
  --fixed-opponent-id bc_v3a_parent `
  --bc-model models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --team-corpus teams/reg_mb_general_v2/manifest.json --team-split train `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json --mechanics-encoding `
  --critic-only --timesteps 2048 --n-steps 2048 `
  --device cuda --preview-mode coverage `
  --rollout-metadata models/experiments/general_team_critic_only_v1/rollouts.jsonl `
  --save-path models/experiments/general_team_critic_only_v1/candidate `
  --dry-run
```

Remove `--dry-run` only after the real bridge canary passes. This diagnostic
keeps the V3a encoder/actor frozen and trains only the PPO value head; inspect
held-out return prediction/ranking and packet parity before allowing actor
updates. The six-run `population_self_play_general_team_v1.json` recipe remains
parked until that value signal is credible.

## Self-play integration contract

The training bridge now accepts a symmetric corpus rather than requiring one
fixed learner roster. It:

1. samples two independently chosen training teams per battle;
2. balances each team across learner/opponent and p1/p2 roles;
3. avoids same-family mirror matchups unless requested as a diagnostic;
4. balances opponent policy kinds (BC/PPO/heuristic/random) for the PFSP arm;
5. persists learner/opponent team IDs, family IDs, file hashes, policy IDs/kinds,
   seed, and orientation for every rollout;
6. records team-macro, family-macro, matchup-macro, and orientation metrics in
   `evaluate_general_team_baseline.py`;
7. keeps validation and holdout teams out of PPO updates, critic updates, PFSP
   payoffs, reward normalization, and checkpoint selection inputs as applicable;
8. verifies initialization and inference contracts across every distinct roster.

The first general-team run should remain a matched short canary after the
baseline is understood. Do not replace fixed-roster live evaluation: it remains
one dated execution-regression slice inside the broader generalization gate.

## Reward-aligned critic gate (2026-08-30)

The prior critic report repeated terminal battle points over every decision. The
new transition contract fixes that measurement: `CleanVGCRLEnv` records the
reward, discount, `terminated`/`truncated` flags, scheduled seed, team/family
lineage, policy IDs, and reward/transition contract hashes for every action.
`return_to_go` is computed backward from those exact fields and the evaluator
recomputes it before accepting a packet. Censored episodes are retained in the
artifact but excluded from the primary target metrics.

The validation artifact is
`models/experiments/general_team_reward_aligned_v1/validation_rollouts.json`:
168 battles (84 against `bc_v3a_parent`, 84 against `max_damage_pool`), 1,561
transitions, all 42 validation families in both orientations, and zero censored
or error rows. Random guardrails are excluded. The reward contract hash is
`a7b0974625ffd91821a68eb59ef777e52f1c57e850de988871e5de2999578190`; the
transition contract hash is
`9060964010944a8396e2f96e7f7e043f5a0b86424b39f8affca3c531e127a833`.

After starting the pinned local Showdown server, reproduce the collection with:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/collect_reward_aligned_rollouts.py `
  --corpus teams/reg_mb_general_v2/manifest.json `
  --league config/league/reg_mb_population_self_play_v1.json `
  --split validation --battles 84 --seed 20260830 `
  --opponent-ids bc_v3a_parent,max_damage_pool `
  --checkpoint models/experiments/general_team_critic_only_v1/candidate_init.zip `
  --v3a-model models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --device cuda --preview-mode coverage `
  --out models/experiments/general_team_reward_aligned_v1/validation_rollouts.json
```

Three actor-frozen, family-balanced critic-only arms used the same typed V3a
actor and 4,096 PPO steps each:

| seed | battle EV | family EV | family correlation | actor packet parity |
| --- | ---: | ---: | ---: | --- |
| 20260827 | −0.0006 | +0.0007 | +0.027 | exact |
| 20260828 | −0.0005 | +0.0021 | +0.071 | exact |
| 20260829 | +0.0010 | +0.0036 | +0.105 | exact |

Family bootstrap intervals for explained variance and correlation crossed zero
for every seed. The aggregate gate is recorded in
`models/experiments/general_team_reward_aligned_v1/reward_aligned_critic_summary.json`
and is **not passed**. Keep the actor frozen; do not start PFSP or an actor PPO
canary. The exact evaluator is
`scripts/evaluate_reward_aligned_critic.py`, and the multi-seed gate summary is
`scripts/summarize_reward_aligned_critic.py`.

The substantive-only training filter is available as
`scripts/train_league.py --opponent-policy-kinds bc,max_damage`; it is applied
before policy-kind balancing and PFSP weighting. During this run a latent
dual-force fallback bug was also fixed: synthetic force-switch battle objects
may omit `teampreview`, so `move_order.py` now treats the missing attribute as
false. Full verification after the fix: 691 passed, 10 skipped.

Seed 20260828 was rerun after that fix in
`models/experiments/general_team_reward_aligned_v1/critic_seed_20260828_repaired/`;
the aggregate summary uses its checkpoint and held-out report. The original
same-seed directory is retained as an audit trail, but is not used for the
decision because it contained one opponent fallback event.

The next decision is therefore the one in the research plan: either collect a
larger, richer action-quality/Q corpus using the already diverse 622-team
source, or first improve the reward/value target. Do not interpret the tiny
positive family point estimates above as a credible critic signal.
