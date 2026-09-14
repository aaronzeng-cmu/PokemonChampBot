# Model behavior alignment audit

**Audit date:** 2026-08-24  
**Scope:** Regulation MC doubles behavior from replay supervision through BC,
PPO league training, deterministic evaluation, and Champions CV deployment.

## Outcome

The executable action contract is now aligned. On 136 exact saved Champions
model inputs (128 ordinary decisions and 8 force-switch decisions), all of the
following returned the same canonical action pair:

- the V2b BC reference evaluator and the Champions `BCPolicy` wrapper;
- the V2b BC checkpoint and a freshly initialized PPO policy;
- direct Stable-Baselines3 evaluation of the completed V5 PPO checkpoint and
  the Champions `PPOPolicy` wrapper.

Each comparison was **136/136 exact**. A real Showdown mirror probe of V5 also
matched the independent direct and Gym-style policy instances on **110/110**
same observation/mask packets, including 4/4 first observations, masks, and
actions. These are behavior-contract results, not candidate-strength results.

Regulation, tensor, and action-space inputs are consistent: battle format
`gen9championsvgc2026regmc`, observation shape `(39, 25)`, and two 107-entry
canonical action masks.

## Defects corrected

1. PPO deterministic inference formerly chose slot A greedily before choosing
   slot B. V2b BC instead selects the global normalized joint MAP action. PPO
   validation, deterministic Showdown play, and live deployment now use the
   same global decoder. Stochastic PPO rollouts still sample sequentially, as
   required by the training distribution.
2. Constructing a PPO policy from BC could apply Stable-Baselines3 orthogonal
   initialization after loading the BC feature extractor. The custom policy now
   defaults `ortho_init` to false; training scripts may still explicitly
   initialize trainable PPO heads.
3. The live context report displayed the legacy unconditioned slot-B head and a
   greedy action rather than the action actually sent. It now calls the active
   policy decoder and reports slot-B probabilities conditioned on selected
   slot A.
4. Champions deployment silently upgraded some selected moves to Mega variants.
   That postprocessor was removed: deployment now executes the learned canonical
   action exactly.
5. Champions forced replacement used the first eligible party row. In doubles,
   it now obtains the model's canonical force-switch choice and maps that roster
   choice to the current UI row, retaining a guarded heuristic only when the
   live state cannot be mapped safely.
6. Champions deployment could load only BC `.pt` checkpoints. It now loads PPO
   `.zip` checkpoints through a deterministic wrapper using the same masks and
   decoder as evaluation.
7. Several older evaluation and diagnostic scripts directly called the base
   two-head model. For V2b that accidentally evaluated the unconditioned slot-B
   head. They now use the checkpoint-aware conditional outputs and joint legal
   decoder.
8. Protocol capture is mandatory for doubles learned players. It is part of the
   observation and legality contract, not optional logging. Direct, Gym, and
   frozen league players therefore no longer fall back to different inputs.

## Intentional differences

- PPO training rollouts sample from the conditioned policy; validation,
  promotion evaluation, and deployment use deterministic global joint MAP.
- Battle-policy league training defaults to model-independent coverage preview,
  deterministically choosing four ordered slots from each battle tag so every
  roster member participates over time.
  Production-style evaluation and Champions deployment use the separately
  learned preview policy. A candidate must pass both preview regimes before
  promotion.
- Production still points to `models/bc_transformer_latest.pt`, while league
  research starts from `bc_reg_mb_policy_v2b_w1_5.pt`. This is intentional: V2b
  has not passed the qualitative live promotion gate.

## Historical V5 mismatch and remediation

The action mechanics align, but the trained policy distribution does not align
with live deployment. League training uses the fixed Showdown roster:

`Kingambit / Basculegion / Charizard / Whimsicott / Garchomp / Glimmora`

Champions live deployment uses:

`Sinistcha / Ceruledge / Floette Eternal / Alolan Ninetales / Incineroar / Milotic`

Consequently, V5 learned battle behavior for a different agent roster than the
one the live bot controls. V5 remains **not ready for live promotion**.

Future league runs now default to `teams/champions_live_team.txt`. Its species,
ability, item, move order, Mega item, and HP stat points match
`teams/champions_live_team.json`. A real Regulation MB Showdown smoke battle
accepted all six sets and resolved exact live maximum HP values:

`178 / 181 / 156 / 150 / 202 / 202`

The live JSON does not record nature, non-HP stat points, or Tera type. The
Showdown export therefore uses documented role-based nature/non-HP assumptions
and leaves Tera types unspecified. Replace those assumptions if an exact
Champions team export becomes available; do not describe them as observed data.

The trainer accepts `--team` and binds its resolved path and SHA-256 into the
candidate sidecar. Mirror league members receive the same team text. Evaluation,
direct/Gym parity, and pipeline auditing recover the team from candidate
metadata automatically, while metadata-free V5 continues to fall back to its
historical Regulation MB team.

A four-battle live-team coverage smoke selected `/team 3461`, `2431`, `6153`,
and `6541` identically for both mirror clients. Thus slots 5 and 6 participated,
and independent execution still matched on 113/113 same policy packets plus
4/4 first observations, masks, and actions. The report is
`logs/eval/pipeline_alignment/20260824_live_team_coverage_smoke.json`.

## Reproduce

```powershell
conda activate PokemonChampBot
python scripts/audit_pipeline_alignment.py `
  --bc-model models/experiments/bc_reg_mb_policy_v2b_w1_5.pt `
  --ppo-model models/league/runs/v2b_league_05/candidate.zip `
  --out logs/eval/pipeline_alignment/20260824_full_v5.json

python scripts/audit_pipeline_alignment.py `
  --league-team teams/champions_live_team.txt `
  --out logs/eval/pipeline_alignment/20260824_live_team_ready.json

python scripts/audit_clean_rl_direct_parity.py `
  models/league/runs/v2b_league_05/candidate.zip `
  --manifest models/league/runs/v2b_league_05/manifest.json `
  --member-id v2b_league_05_steps_20480 `
  --battles 4 --preview-mode fixed `
  --out logs/eval/pipeline_alignment/20260824_showdown_parity_v5_4.json
```

New league candidate metadata records format, team and seed hashes, tensor and
action shapes, protocol-input requirement, and rollout/deterministic selection
modes. The V5 process began before that metadata addition, so its contract is
bound by the external audit report above rather than rewritten retrospectively.

## Supported-path boundary

Active doubles training and evaluation use `CleanVGCRLEnv`. The older
`VGCRLEnv` / `gym_wrappers.py` path remains only for the explicitly legacy
`audit_rl_env_alignment.py --live` diagnostic; no trainer, promotion evaluator,
or deployment entrypoint imports it. Its associated offline report decoder was
made V2b-aware, but the environment itself is not a supported training path and
should not be used to create candidates.

## 2026-08-29 re-audit

The current supported path was re-audited against 425 exact saved Champions
contexts: 411 ordinary decisions and 14 forced replacements. BC evaluation,
fresh PPO initialization, trained V6 PPO evaluation, and the Champions live
wrapper agreed on every deterministic action (425/425 in each comparison). The
report is `logs/eval/pipeline_alignment/20260829_reaudit.json`. This proves the
behavior contract; it does not replace strength, shadow, or promotion gates.

The re-audit also closed three drift risks:

1. Audit, replay, resume, and checkpoint helpers now use the same backward-
   compatible PPO loader as evaluation and live deployment. Historical V6
   checkpoints therefore receive their recorded embedding compatibility path
   instead of failing or being interpreted by a newer extractor layout.
2. Typed/mechanics BC seeds and live PPO checkpoints now validate their runtime
   feature contract at load time. A missing or wrong typed vocabulary or
   mechanics setting fails closed. Recovered typed V3a still matches a fresh
   zero-update PPO initializer on all 24 frozen validation probes.
3. Every source population-self-play recipe now declares
   `deployment_target: champions_live` and uses
   `teams/champions_live_team.txt`; the runner verifies its exact team hash.
   Artifacts already materialized with `teams/reg_mb_team.txt` remain historical
   offline diagnostics and are not eligible for Champions promotion.

Full-split PPO measurement now reconstructs independent normal-turn masks from
the exact raw replays, matching the live joint decoder. On the typed V3a
initializer it verified 10,829 validation rows from 619 replays, produced only
legal joint actions, and measured 49.9700% slot and 22.9810% joint top-1. The
previous teacher-conditioned measurement was about 0.82 and 1.02 percentage
points higher, respectively, so pre-correction PPO measurement reports must be
rerun before they are used for model selection. Battle holdout outcomes are
unaffected by this reporting defect. The corrected report is
`logs/eval/pipeline_alignment/20260829_typed_v3a_ppo_measurement.json`.
