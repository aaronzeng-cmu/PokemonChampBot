# Counterfactual simulator state forks

Counterfactual Q labels are intentionally collected outside the replay parser.
Each source state is serialized by the pinned local Pokémon Showdown checkout,
restored once per candidate action, and rolled out against a caller-supplied
frozen opponent policy. The collector writes one JSONL row per action. Split
artifacts group by `battle_id`, falling back to `trajectory_id` and then
`source_state_hash`, so neighboring states and sibling actions cannot land in
different train/validation partitions.

## Pin and parity

The active pin is recorded in
[`config/simulator/pokemon_showdown.json`](../config/simulator/pokemon_showdown.json).
The collector refuses a checkout with a different commit, package version, or
generated simulator build. The active `dist/sim/index.js` SHA-256 is recorded
in the pin and in every fork row.
The bridge uses `Battle.toJSON()` and `Battle.fromJSON()` and checks a normalized
hash round trip before collecting.

## Capture a source snapshot

With the sibling checkout built (`C:\Projects\Fun\pokemon-showdown\dist`),
capture an initial M-B team-preview state:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/capture_showdown_snapshot.py `
  --out data/experiments/counterfactual/source_preview.json `
  --p1-team teams/reg_mb_team.txt `
  --p2-team teams/reg_mb_team.txt `
  --seed 1,2,3,4
```

The snapshot command is mainly a smoke/fixture helper. For useful Q labels,
save a decision-point snapshot from the battle driver after team preview and
before the action under study. A production source envelope should include the
exact agent-perspective typed token frame, both legality masks, six-species
roster, request/force-switch state, simulator snapshot, and feature/vocabulary
hashes. Pass those fields through `--source-metadata`; the output then contains
`{"snapshot": ..., "source": ...}`.

For example, the metadata file can be assembled by the battle driver as:

```json
{
  "battle_id": "replay-or-trajectory-id",
  "agent_side": "p1",
  "tokens": [[0, 0, 0, 0, 0]],
  "mask_slot0": [true, false],
  "mask_slot1": [true, false],
  "roster_species": ["kingambit", "basculegion", "charizard", "whimsicott", "garchomp", "glimmora"],
  "request_type": "turn",
  "force_switch": [false, false],
  "feature_contract": {},
  "typed_vocab_sha256": "..."
}
```

The real driver should write the complete `[39, 25]` typed token frame and
107-wide masks; the abbreviated values above only show the field names.

## Collect forks

Create a JSON array of validated candidate records. Each record stores both
canonical IDs for evaluation and the exact Showdown choice used by the
simulator. In a doubles move request, a joint choice contains both slot
choices, for example `"move 1 +1, move 2 +1"`.

```powershell
Set-Content data/experiments/counterfactual/actions.json '[
  {"slot0": 17, "slot1": 18, "choice": "move 1 +1, move 2 +1"},
  {"slot0": 22, "slot1": 18, "choice": "move 2 +1, move 2 +1"}
]'
conda run --no-capture-output -n PokemonChampBot python scripts/collect_counterfactual_forks.py `
  --snapshot data/experiments/counterfactual/source_turn.json `
  --actions data/experiments/counterfactual/actions.json `
  --out data/experiments/counterfactual/forks.jsonl `
  --split-out data/experiments/counterfactual/split `
  --pin config/simulator/pokemon_showdown.json `
  --opponent-choice 'move 1 +1, move 1 +1' `
  --opponent-policy-id frozen_baseline_v1 `
  --opponent-checkpoint models/experiments/ma_ablation_v3_selected/mb_only_s20260827.pt `
  --horizon 8 `
  --prng-seeds '[[101,0,0,0],[102,0,0,0],[103,0,0,0],[104,0,0,0]]' `
  --wall-clock-cap 30
```

The CLI uses a fixed opponent choice for smoke runs.  Training collection
should call `StateForkCollector.collect` from a driver that supplies a frozen
opponent-policy callback (and, if desired, a frozen continuation policy for
the agent).  Record the policy/checkpoint identifiers in every row; do not
mix opponent policies within one comparison group without recording the
mixture assignment.

Each row records a self-contained source artifact plus a candidate record,
return/censoring status, future PRNG seed, agent/opponent policy/checkpoint,
horizon, HP-difference diagnostic, final-state hash, simulator commit, and
generated-build hash. Capped runs have `censored=true` and no terminal return.
`scripts/evaluate_counterfactual_ranking.py` aggregates repeated seeds by
source/canonical action and does not require a hand-authored state index (the
old `--state-index` path remains a compatibility fallback). It loads the Q
encoder separately from an untouched policy checkpoint, validates the Q
artifact's model/vocabulary/feature/simulator lineage, reports exact expected
random metrics plus an empirical random draw, and separates switch selection
from switch-only ranking.

## Train and evaluate fork-supervised Q

The fork-specific trainer uses twin-Q Huber regression plus a within-source
pairwise ranking loss. It saves a jointly trained encoder when
`--train-encoder` is enabled, together with the feature and simulator
provenance needed for an exact reload:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/train_counterfactual_q.py `
  --model models/experiments/architecture_ablation_7m_v1/flat_7m_s20260827.pt `
  --forks data/experiments/counterfactual/forks.jsonl `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --simulator-pin config/simulator/pokemon_showdown.json `
  --heads-out models/experiments/counterfactual/q_heads.pt `
  --out models/experiments/counterfactual/q_train_report.json `
  --max-updates 500 --train-encoder

conda run --no-capture-output -n PokemonChampBot python scripts/evaluate_counterfactual_ranking.py `
  --model models/experiments/architecture_ablation_7m_v1/flat_7m_s20260827.pt `
  --heads models/experiments/counterfactual/q_heads.pt `
  --forks data/experiments/counterfactual/forks.jsonl `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --simulator-pin config/simulator/pokemon_showdown.json `
  --out models/experiments/counterfactual/q_ranking_report.json
```

## Gates and pilot

Run the deterministic two-state × three-action × two-seed contract gate with
`scripts/run_counterfactual_micro_gate.py`. It uses real typed MB observations
but a tiny deterministic backend, so it exercises collection, JSONL reload,
training, scoring, and evaluation without a manual state index. The bounded
production plan can be written without launching rollouts:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_pilot.py `
  --states 64 --actions 6 --future-seeds 4 --opponent-policies 2 `
  --out-dir models/experiments/counterfactual_pilot_v1
```

This produces 3,072 planned rollouts. The executable local-Showdown pilot uses
the pinned simulator and self-contained generated observations (it is a
simulator pilot, not a replay/live-state provider):

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_pilot.py `
  --execute --states 64 --actions 6 --future-seeds 4 --opponent-policies 2 `
  --horizon 32 --wall-clock-cap 30 `
  --out-dir models/experiments/counterfactual_pilot_v1 `
  --p1-team teams/reg_mb_team.txt --p2-team teams/reg_mb_team.txt `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --simulator-root ..\pokemon-showdown `
  --pin config/simulator/pokemon_showdown.json
```

The run writes `pilot_sources.jsonl`, `pilot_forks.jsonl`, and a provenance
report. Candidate surfaces are variable-size: states with fewer than the
requested six legal joint actions are retained rather than structurally
filtered out. Source rows should be stratified across ordinary turns, forced
switches, endgames, and uncertain policy decisions when a suitable provider is
available. For a reproducible held-out gate, split by complete battle with
`scripts/split_counterfactual_forks.py`, train only on the training artifact,
and evaluate the validation artifact. Bootstrap metrics by source battle, not
individual sibling rows. Promote Q only when held-out paired regret improves
over the untouched policy and exact random baselines without sacrificing
best-action accuracy.

### Battle-grouped cross-validation

Reuse an existing fork corpus without trajectory leakage using the five-fold,
two-seed salvage runner:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_cv.py `
  --model models/experiments/architecture_ablation_7m_v1/flat_7m_s20260827.pt `
  --forks models/experiments/counterfactual_pilot_v1/pilot_forks.jsonl `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --simulator-pin config/simulator/pokemon_showdown.json `
  --out-dir models/experiments/counterfactual_cv_v1 `
  --folds 5 --seeds 20260828,20260829 `
  --epochs 10 --max-updates 500 --device cuda
```

This compares frozen-encoder and jointly trained Q arms against the untouched
policy, analytical random, and empirical random baselines. The report includes
paired Q-minus-policy bootstrap intervals and per-fold provenance.

### General-team V3a collection (current)

The current counterfactual target is the recovered typed V3a checkpoint, not
the historical 7M flat checkpoint.  Its registry is
[`config/counterfactual/policy_registry_v2.json`](../config/counterfactual/policy_registry_v2.json);
the registry is `scheduler_bound`, so a policy entry must not contain a fixed
team.  Team/family IDs, hashes, split, orientation, and the effective policy
IDs are attached to every source and fork row by
[`scripts/run_counterfactual_general_team.py`](../scripts/run_counterfactual_general_team.py).

The driver samples Regulation MB teams family-first from the train split,
alternates the learner between p1 and p2, and rejects holdout collection.  It
invokes the real pinned Showdown pilot with V3a source trajectories, V3a and
the simulator-native MaxDamage continuation strata, four common future seeds,
and optional adaptive seeds for tied actions.  Ordinary states use V3a top-K
plus a damaging exploratory candidate; forced-switch states retain every
legal joint candidate.

Dry-run and bounded execution examples:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_general_team.py `
  --battles 4 --states-per-battle 2 --actions 6 `
  --future-seeds 4 --adaptive-future-seeds 1 --horizon 16 `
  --out-dir models/experiments/counterfactual_general_team_q_v1

conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_general_team.py `
  --execute --battles 4 --states-per-battle 2 --actions 6 `
  --future-seeds 4 --adaptive-future-seeds 1 --horizon 16 `
  --policy-device cpu `
  --out-dir models/experiments/counterfactual_general_team_q_v1
```

The executable driver writes an immutable `team_schedule.json`,
`collection_config.json`, `sources.jsonl`, `forks.jsonl`, and
`collection_report.json`.  Censored rows remain censored.  Train the
frozen-encoder twin-Q head against terminal win/loss returns (the shaped HP
difference is diagnostic only), then evaluate on the same collected surface:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/train_counterfactual_q.py `
  --model models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --forks models/experiments/counterfactual_general_team_q_v1/forks.jsonl `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --policy-registry config/counterfactual/policy_registry_v2.json `
  --simulator-pin config/simulator/pokemon_showdown.json `
  --heads-out models/experiments/counterfactual_general_team_q_v1/q_heads.pt `
  --out models/experiments/counterfactual_general_team_q_v1/q_train_report.json `
  --max-updates 500 --device cuda

conda run --no-capture-output -n PokemonChampBot python scripts/evaluate_counterfactual_ranking.py `
  --model models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --policy-model models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --heads models/experiments/counterfactual_general_team_q_v1/q_heads.pt `
  --forks models/experiments/counterfactual_general_team_q_v1/forks.jsonl `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --simulator-pin config/simulator/pokemon_showdown.json `
  --out models/experiments/counterfactual_general_team_q_v1/q_ranking_report.json `
  --device cuda
```

The trainer records `terminal_win_rate` as the authoritative target and
explicitly excludes censored/nonterminal rows.  Do not connect the resulting
head to bounded reranking or live play until paired regret, family-bootstrap
intervals, forced-switch/endgame slices, and an unseen-team evaluation all
pass.

The completed salvage report is
`models/experiments/counterfactual_cv_v1/counterfactual_cv_report.json`.
Across the two seeds, frozen Q reached 0.430 Spearman / 0.516 best-action
accuracy / 0.281 regret, while joint Q reached 0.428 / 0.531 / 0.252. The
untouched policy was 0.067 / 0.328 / 0.504. These are same-team, generated-
simulator diagnostics; the paired improvement is not yet a live reranking
gate, and the next corpus must include independent battles and forced-switch
states.

### Measurement and diversity canary

The corrected CV runner writes both state-weighted estimates and equal-weight
battle-macro estimates. Confidence intervals remain source-battle bootstraps,
and the report includes a direct paired `joint_minus_frozen` comparison for
each seed. All ranking metrics are explicitly scoped to the collected
candidate surface; they are not estimates over the complete legal joint action
space. The updated report is
`models/experiments/counterfactual_cv_v2/counterfactual_cv_report.json`.

Frozen-encoder Q is the primary arm. Jointly trained Q is an ablation because
the two seeds do not consistently favor encoder updates: in the v2 report,
joint minus frozen regret is −0.039 battle-macro points for one seed and +0.024
for the other, with both paired intervals crossing zero. Do not connect either
arm to live or bounded reranking from this same-team corpus.

Run the orientation-balanced diversity canary from its MB-authoritative
configuration:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_diversity_canary.py `
  --config config/counterfactual/diversity_canary_v1.json `
  --out-dir models/experiments/counterfactual_diversity_canary_v7
```

The canary orchestrates two battles per orientation across four MB-legal
matchups, records p1 and p2 agent perspectives, includes ordinary/move,
single- and double-forced-switch, voluntary-switch, pivot-history, and endgame
strata, and retains variable candidate counts. Every legal joint candidate is
retained for forced-switch source states; ordinary move states use the bounded
candidate budget. `team_orders` is configurable;
the canary uses `5612` on alternating battles so late pivot-capable roster
members can be active. Censored rollouts are retained and labelled rather than
silently assigned a zero terminal return.

The completed canary report is
`models/experiments/counterfactual_diversity_canary_v7/diversity_canary_report.json`.
It passed the structural gate with 4 matchups, 16 battles, 43 source states,
1,760 fork rows, both orientations, and all required strata. There were 814
terminal rows and 946 censored rows (53.8% censoring at the eight-turn cap),
so the artifact is suitable for checking schema/coverage but is not yet a
large generalization corpus. Its generated continuation labels are the
built-in `base-power` and `random` policies; V3a, historical, and
max-damage checkpoint-backed opponent policies remain a follow-up before the
128–256-battle collection. Keep MB authoritative and preserve any legacy-MA
team provenance in later artifacts.

### Frozen policy registry and matched horizon gate

`config/counterfactual/policy_registry_v1.json` freezes
`bc_flat_7m_s20260827` (SHA-256
`a0bc2593e53e6adb3f445b5269f820d68d3de601b2f290334570f66bae3a424a`) and
records the typed V3a recovery, historical PPO, actual MaxDamage contract,
and explicitly named heuristic guardrails. `PolicyBinding` fingerprints
checkpoint/team files and rejects MA entries or a base-power policy labelled
as `max_damage`. New fork rows include `policy_context` with effective IDs,
kinds, decoder/checkpoint/team hashes, and p1/p2 orientation. The local pilot
can execute flat BC/PPO callbacks and use their legal top-K actions for ordinary
candidate surfaces; forced-switch surfaces remain exhaustive.

Run the matched horizon coverage screen with:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_horizon_canary.py `
  --config config/counterfactual/diversity_canary_v1.json `
  --out-dir models/experiments/counterfactual_horizon_canary_v1 `
  --horizons 8,16 `
  --policy-registry config/counterfactual/policy_registry_v1.json
```

The completed report is
`models/experiments/counterfactual_horizon_canary_v1/horizon_canary_report.json`.
With the frozen target driving continuations, the 8-turn arm has 157/220
terminal action groups and 14/43 rankable source states (68.8% censoring), so
it fails every coverage gate. The 16-turn arm has 241/242 terminal groups and
39/47 rankable source states (83.0%); its switch and forced-switch slices are
60.0% and 66.7%, below the 70% gates. The overall matched report is therefore
`incomplete`, with promotion `blocked_policy_labels`: the target binding is
exercised, but opponents remain built-in heuristics and actual max-damage is
not yet collected. Keep censored rows censored, do not promote HP differential
to a target, and do not launch the 128–256-battle unseen-team corpus or
bounded/live reranking until checkpoint-backed historical/max-damage labels
are actually executed.

### Final-confirmation policy and coverage gates

The small unseen-team policy gate compares the recovered V3a flat checkpoint,
the matched MB-only flat continuation, and the frozen registry target on the
same generated source states. It includes both p1/p2 orientations and PPO
plus the simulator-native MaxDamage continuation. The gate is deliberately
candidate-only: it records a provisional ordering and never edits the policy
registry. Run it with:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_unseen_team_gate.py `
  --config config/counterfactual/unseen_team_gate_v1.json `
  --out-dir models/experiments/counterfactual_unseen_team_gate_v4 `
  --seed-base 20260831
```

The 16-turn coverage gate can override battle/state counts and policy strata
without editing the base canary configuration. Forced-switch strata require
explicit `forceSwitch` flags; a global `switch` request with a waiting side is
not counted as forced. Use a checkpoint target, historical PPO, and the
simulator-native MaxDamage adapter for the final label-coverage screen:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_horizon_canary.py `
  --config config/counterfactual/diversity_canary_v1.json `
  --out-dir models/experiments/counterfactual_horizon_canary_v7 `
  --horizons 16 --battles-per-orientation 3 --states-per-battle 6 `
  --min-forced-states 24 --min-double-forced-states 2 --min-endgame-states 4 `
  --agent-policy-id bc_flat_7m_s20260827 `
  --opponent-policy-ids ppo_reg_mb_v2b_league06,opponent:max-damage-v1 `
  --generation-policy-styles base-power,base-power `
  --team-orders 5612,1234
```

Do not start the 128–256-battle corpus or Q training unless the report passes
the terminal-group, overall rankability, orientation, forced-switch, and
minimum-sample gates. If it passes, keep the exact registry target and
simulator/build hashes in every corpus row; otherwise improve source-state
coverage before collecting more labels.

### Medium stratified confirmation (2026-08-31)

The next confirmation collection is quota-aware and remains MB-authoritative.
`run_counterfactual_general_team.py` can restrict a deterministic schedule to
a family pool (so a 48-battle train schedule can repeat 24 families in both
orientations), defer source states until early/middle/late or tactical quotas
are observed, and cap the number of simulator requests visited per battle.
The pilot keeps canonical slot IDs and exact Showdown choices together,
extends any censored source/opponent surface from the base horizon to an
explicit 32-turn horizon using the same common-random seed vectors, and writes
censoring by action, opponent policy, and coverage stratum. A second
`effective_action_group_censoring` summary counts a group as resolved when
any attempted horizon produces a terminal return; the raw censored rows remain
in the artifact and are never relabelled as zero.

Example bounded train/validation collection:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_general_team.py `
  --execute --split train --battles 48 --family-pool-size 24 `
  --states-per-battle 6 --actions 6 --future-seeds 4 `
  --adaptive-future-seeds 4 --horizon 16 --censored-horizon 32 `
  --max-state-requests 64 --phase-quotas early=1,middle=1,late=1 `
  --strata-quotas forced_switch=1,pivot=1,endgame=1 `
  --out-dir models/experiments/counterfactual_general_team_q_medium_train_v2

conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_general_team.py `
  --execute --split validation --battles 24 --family-pool-size 12 `
  --states-per-battle 6 --actions 6 --future-seeds 4 `
  --adaptive-future-seeds 4 --horizon 16 --censored-horizon 32 `
  --max-state-requests 64 --phase-quotas early=1,middle=1,late=1 `
  --strata-quotas forced_switch=1,pivot=1,endgame=1 `
  --seed 20260835 --battle-id-prefix q_medium_validation_v1 `
  --out-dir models/experiments/counterfactual_general_team_q_medium_validation_v1
```

Train three frozen-encoder Q seeds on the same train artifact and evaluate
each on the same validation artifact with:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_q_confirmation.py `
  --model models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --train-forks models/experiments/counterfactual_general_team_q_medium_train_v2/forks.jsonl `
  --validation-forks models/experiments/counterfactual_general_team_q_medium_validation_v1/forks.jsonl `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --policy-registry config/counterfactual/policy_registry_v2.json `
  --simulator-pin config/simulator/pokemon_showdown.json `
  --seeds 0,1,2 --max-updates 1000 --device cuda `
  --out-dir models/experiments/counterfactual_general_team_q_medium_confirmation_v1
```

`evaluate_counterfactual_ranking.py` now retains the historical pooled report
and additionally scores each opponent continuation arm separately. It reports
paired regret/accuracy by opponent policy, p1/p2 orientation, ordinary versus
forced/voluntary/pivot/endgame surfaces, and roster family, with source-battle
and family bootstrap intervals. These metrics are still scoped to the
collected candidate surface, not the complete legal joint action space.
Do not connect any of these heads to simulator reranking or live play unless
the preregistered censoring, three-seed, ordinary/switch/endgame, orientation,
opponent, and family-bootstrap gates pass.

The medium confirmation artifacts completed on 2026-08-31. The train split
(`models/experiments/counterfactual_general_team_q_medium_train_v2/`) contains
217 quota-selected states from 24 families and 12,676 fork rows (4.5% raw
censoring after extension). The validation split
(`models/experiments/counterfactual_general_team_q_medium_validation_v1/`)
contains 111 states from 24 battles and 12 families in both orientations, with
7,576 rows (7.5% raw censoring; 1,074/1,074 action groups have a terminal
outcome). The validation censor rate therefore misses the preregistered 5%
target even though the action groups are resolved.

The three-seed frozen-encoder Q confirmation is recorded in
`models/experiments/counterfactual_general_team_q_medium_confirmation_v1/q_confirmation_report.json`.
Seeds 1 and 2 have small negative battle-macro regret deltas, but seed 0 is
positive; the mean Q-minus-policy regret delta is +0.0072 and all three
battle-bootstrap upper bounds remain above zero. Ordinary-move and
forced-switch slices are not consistently improved, with orientation and
MaxDamage stability also failing the gate. The report now records battle- and
family-bootstrap intervals and an explicit `gate.status: fail`. Keep this Q
head disconnected from simulator reranking and live play; improve stratified
collection before any larger corpus or representation-unfrozen experiment.

Implementation note: source observations are interned during JSONL reload to
avoid duplicating serialized tokens/snapshots per candidate, and the general
collector's effective-censoring report accumulator is covered by a regression
test. Helping Hand/self-target candidate generation remains covered as well.

### Corrected final-confirmation artifacts (2026-08-29)

The first post-review 16-turn rerun exposed two implementation issues before
the gate was trusted. Fainted slots were returned as an empty fragment before
their legal replacement choices were enumerated, and a waiting agent side was
discarded when the opponent had a forced replacement. Both are fixed in
`run_counterfactual_pilot.py`; forced fragments now retain every legal bench
combination and wait-side requests are advanced without creating an agent
decision. The coverage summarizer also counts only explicit `forceSwitch`
flags as forced-switch states, never voluntary `switch` requests.

The authoritative rerun is
`models/experiments/counterfactual_horizon_canary_v10/horizon_canary_report.json`
and uses the frozen target, historical PPO and simulator-native MaxDamage
continuations. It is the decision artifact for the 16-turn coverage gate;
the earlier v8/v9 directories are debugging/provisional runs. The pilot
probe `models/experiments/_forced_capture_probe` verifies that a fainted slot
produces canonical `switch n, pass` candidates.

The v10 totals are 138 source states, 661 canonical action groups, and 100%
terminal action-group coverage (661/661). Of 5,288 rollout rows, 424 are
explicitly censored. Only 85 source states are rankable (61.6%): p1 is 47/69,
p2 is 38/69, forced-switch is 8/36 (22.2%), and endgame is 27/65 (41.5%).
The configured sample floors pass (36 forced, 4 double-forced, 65 endgame),
but the rankability gates fail, so this is a coverage failure rather than a
terminal-label failure.

The unseen-team policy comparison is
`models/experiments/counterfactual_unseen_team_gate_v7/unseen_team_gate_report.json`.
It generates one shared target-policy source/label surface (16 battles, both
orientations) and ranks that same surface with V3a, matched-flat and target
adapters, preventing policy-dependent source-trajectory leakage. Source
pairing passes and all selected policies have 32/32 selected states; the
structural canary remains incomplete because the small schedule has only two
single-forced-switch states and no double-forced, endgame or pivot-history
states. Its candidate order is provisional and the registry target is not
mutated; no stable promotion decision is justified by this one seed.

A second shared-seed check is recorded in
`models/experiments/counterfactual_unseen_team_gate_v8/unseen_team_gate_report.json`.
It preserves source pairing and the same 32/32 selected-state coverage. V3a
is first and the registry target is third on both seeds; V3a and matched-flat
tie on the second seed. The shared 16-battle surface still lacks the required
forced-switch, double-forced, endgame and pivot-history coverage, so the result
is directional only and the registry target remains unchanged.

The coverage gate is therefore still closed. Do not launch the 128–256 battle
corpus, frozen-Q training, bounded reranking, capacity scaling, or live/shadow
play until the v10 report passes terminal-group (≥90%), overall rankability
(≥80%), orientation/forced slices (≥70%), and the configured forced,
double-forced and endgame sample floors. All censored rows remain explicitly
censored rather than being converted to zero returns.

### Expanded tactical readiness contract (2026-08-30)

The horizon and diversity canaries now share
`src/doubles/rl/counterfactual_strata.py`. In addition to the original forced,
endgame, voluntary-switch, and pivot slices, it classifies low-HP boards,
speed-order-sensitive states, visible type-immunity interactions, active choice
locks, and explicitly uncertain observations. Explicit `coverage_tags` remain
available to label source-provider facts that cannot be reconstructed safely
from a simulator snapshot.

`coverage_minimums` may specify `<stratum>_source_states` for every shared
stratum and `terminal_seeds_per_action`. The horizon report verifies that every
candidate action for a source received the identical `(opponent policy, future
PRNG seed)` set; a mismatch fails `common_random_numbers_pass`. The base canary
configuration now requires the new rare-state floors, so it is expected to
remain incomplete until the source provider deliberately captures them.

### Symmetry repair, long-horizon recensoring, and representation ablation (2026-08-31)

The p1/p2 audit found a real orientation defect in historical packet artifacts:
move imputation was only applied for literal `p1`, and two fallback RNG seeds
included the agent side. Imputation is now side-neutral and deterministic by
species/team/slot. Existing source snapshots were restored and their current
frames, masks, rosters, and request metadata refreshed; labels and rollouts were
not recollected. The full validation packet audit is
`models/experiments/counterfactual_general_team_q_medium_validation_v2_packet_fixed/symmetry_audit_v2.json`:
111/111 snapshots and 222/222 mirrored token, mask, roster, and candidate
feature checks pass, with 7,007 reward-sign checks and no failures. The
recensored artifact also passes the same audit (7,566 checks); its report now
records the full fork SHA-256.
The fully recensored training artifact passes as well: 217/217 snapshots,
434/434 mirrored packet/mask/roster/feature checks, and 12,673 reward-sign
checks with no failures.

Only the censored keys were rerun at a 48-turn horizon. Terminal rows were
preserved and no terminal rows were recollected. The merged artifacts are
`models/experiments/counterfactual_general_team_q_medium_validation_v2_recensored/`:
7,568 rows, 111 source states, 2 residual V3a censors (0.046%), and zero
MaxDamage censors; and
`models/experiments/counterfactual_general_team_q_medium_train_v2_recensored/`:
12,673 rows with zero censors for either opponent policy. Censored outcomes
remain excluded from labels.

The matched representation screen is
`models/experiments/counterfactual_q_representation_ablation_v2/representation_ablation_report.json`.
It trains frozen, partial-final-block, and joint encoder arms for three seeds
on the same fully recensored train artifact and evaluates on the same 12-family
validation surface. Mean battle-macro Q-minus-policy regret deltas were
−0.0073 (frozen), −0.0069 (partial), and −0.0183 (joint). None passes the
promotion gate: no arm has confidence-bound upper limits below zero across all
seeds, forced-switch regret is not consistently improved, and partial/joint
orientation or opponent slices are unstable. The report is therefore a
selection diagnostic only; do not run the sealed 42-family confirmation,
simulator reranking, PPO, or live play from these heads.

To reproduce the matched screen (CPU is deterministic enough for the
artifact-level comparison; use the same device for all arms), run:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_q_representation_ablation.py `
  --model models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --train-forks models/experiments/counterfactual_general_team_q_medium_train_v2_recensored/forks.jsonl `
  --validation-forks models/experiments/counterfactual_general_team_q_medium_validation_v2_recensored/forks.jsonl `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --policy-registry config/counterfactual/policy_registry_v2.json `
  --simulator-pin config/simulator/pokemon_showdown.json `
  --validation-collection-report models/experiments/counterfactual_general_team_q_medium_validation_v2_recensored/recensor_report.json `
  --modes frozen,partial,joint --seeds 0,1,2 `
  --epochs 8 --max-updates 1000 --lr 1e-4 --bootstrap 1000 `
  --device cpu --out-dir models/experiments/counterfactual_q_representation_ablation_v2
```

The runner stores one train/evaluation log and checkpoint per arm, records
which encoder parameters were trainable, and evaluates every arm against the
same untouched V3a policy. A failed selection gate is expected to leave all Q
heads disconnected from reranking and live play. The gate checks both the
pooled validation censor rate and every recorded opponent-policy censor bucket.

### Mirrored validation, tactical audit, and battle-count scaling (2026-08-31)

Two follow-up controls are now available. `run_counterfactual_mirrored_validation.py`
restores each selected source snapshot, swaps the serialized p1/p2 sides, and
replays the exact canonical candidate, continuation policy, future PRNG seed,
and recorded horizon. It rebuilds the opposite first-person packet and writes
paired outcomes to `mirrored_forks.jsonl` and `mirrored_pairs.jsonl`. Packet
history is compared by current frame; realized terminal horizons are not used
as the pairing key. The report is a diagnostic control and does not authorize
reranking or live play. Example:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_mirrored_validation.py `
  --forks models/experiments/counterfactual_general_team_q_medium_validation_v2_recensored/forks.jsonl `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --policy-registry config/counterfactual/policy_registry_v2.json `
  --simulator-root ..\pokemon-showdown --pin config/simulator/pokemon_showdown.json `
  --sample-count 24 --policy-device cpu `
  --out-dir models/experiments/counterfactual_mirrored_validation_v2
```

`evaluate_counterfactual_ranking.py` now retains an `action_details` surface
for every rankable source. `build_counterfactual_decision_audit.py` uses it
to select the largest empirical Q gains and regressions and emits both JSON
and Markdown. Each entry includes compact battle state, legal canonical and
Showdown choices, Q/V3a scores, terminal return values, censor/terminal
counts, and future seeds. This remains a manual forensic report, not a
promotion metric:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/build_counterfactual_decision_audit.py `
  --ranking-report models/experiments/counterfactual_q_representation_ablation_v2/frozen/seed_0/q_ranking_report_with_action_details.json `
  --forks models/experiments/counterfactual_general_team_q_medium_validation_v2_recensored/forks.jsonl `
  --count 25 `
  --out models/experiments/counterfactual_q_representation_ablation_v2/frozen/seed_0/tactical_decision_audit.json
```

`run_counterfactual_q_scaling.py` selects whole independent source battles,
keeps sibling states together, and evaluates training fit plus one fixed
validation artifact for frozen and partial encoders over matched seeds and
updates. Its default `25%,50%,100%,2x,4x` schedule records 2x/4x as
`unavailable_requires_new_independent_battles` when the input has only 48
training battles; it never duplicates rows and labels them independent. The
curve is descriptive until each available point has stable family-bootstrap
support:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_q_scaling.py `
  --out-dir models/experiments/counterfactual_q_scaling_v1 `
  --device cuda --seeds 0,1,2 --modes frozen,partial `
  --scales 25%,50%,100%,2x,4x --max-updates 1000
```

The scaling x-axis is independent source battles, never rollout-row count.
Keep all resulting heads disconnected from simulator reranking, PPO, and live
play until the preregistered paired regret, forced-switch, orientation,
opponent, and unseen-family gates pass.

The executed mirror control is
`models/experiments/counterfactual_mirrored_validation_v4/` (24 stratified
validation states, both orientations, 1,359 exact candidate/seed pairs). All
24 current-frame packets match after side swap and every requested row is
replayed once. Dynamic continuation does not yet pass exact parity: 466/1,359
outcomes match (34.3%), and 466/1,359 numeric returns and statuses agree. The corrected report distinguishes 466 exact numeric
return matches from zero both-missing pairs; most original terminal rows
become mirrored horizon censors. This is evidence that the
continuation/simulator path still has a dynamic orientation asymmetry despite
static packet symmetry; it is not a Q promotion result. The v1/v2/v3
directories are retained as harness-debugging artifacts; v4 is the corrected
pairing and metric result.

The executed battle-count curve is
`models/experiments/counterfactual_q_scaling_v1/scaling_curve_report.json`.
It trained frozen and final-block-partial encoders for three seeds at 12, 24,
and 48 independent battles (25%, 50%, and 100%), with 1,000 matched updates,
and evaluated each arm on the fixed 24-battle validation artifact. The mean
held-out Q regret was 0.209 (25%), 0.229 (50%), and 0.250 (100%) for frozen;
partial was 0.216, 0.222, and 0.246. Neither curve is non-increasing (lower is
better), so this screen does not support a data-limited interpretation. The
training-fit diagnostics change with more rows but do not translate to held-
out gains, which is consistent with representation/objective or subset-shift
limits. Because the stored fit statistic is itself regret, its increase with
subset size is not an improvement claim. The requested 2x (96 battles) and 4x
(192 battles) points are marked
unavailable rather than fabricated; new independent battles are required.

### Corrected all-row recollection and fresh mirror control (2026-08-31)

The same-side replay audit
(`models/experiments/counterfactual_same_side_audit_v1/same_side_replay_report.json`)
replayed 32 stratified terminal rows through the repaired continuation path.
Only 4/32 (12.5%) reproduced the complete historical return/terminal/status/
horizon/final-state tuple. Returns matched on 25/32, but final-state hashes
matched on only 4/32. This is sufficient evidence that the old terminal labels
must not be mixed with new labels.

The clean lineage reset is split into two shards and then merged without
historical-label fallback:

* `models/experiments/counterfactual_general_team_q_medium_train_v3_recollected/`
  contains 10,220 unique rows from 217 source states. 10,218 are terminal and
  2 are explicitly censored; every row has `requested_horizon=48`.
* `models/experiments/counterfactual_general_team_q_medium_validation_v3_recollected/`
  contains 6,024 unique rows from 111 source states. 6,019 are terminal and
  5 are explicitly censored; every row has `requested_horizon=48`.

Each shard/merge report records the input artifact hash, corrected collection
code hash, typed-vocabulary and feature-contract hashes, target/continuation
policy checkpoint lineage, pinned simulator commit, generated `dist` SHA-256,
and output artifact hashes. `historical_terminal_labels_preserved` is zero.

The fresh side-swapped diagnostic is
`models/experiments/counterfactual_mirrored_validation_v5_fresh_v2/` (24
stratified validation source states, 1,128 pairs). All 24 packet checks pass.
Exact same-seed outcome tuples match for 651/1,128 pairs (57.7%); choice
sequence parity is reported separately at 0.35%, while full trace parity is
zero. First divergences are retained by kind (continuation action, PRNG,
request event, or simulator event), and seed-batch distribution summaries are
reported separately. The mean absolute action-group return-mean difference is
0.775 with a 0.33 percentage-point censor-rate difference. This remains a
diagnostic: the dynamic side swap is not yet symmetric enough for a promotion
gate, even though static packets are symmetric.

The fresh frozen-versus-joint Q screen is
`models/experiments/counterfactual_q_representation_ablation_v3_fresh/`.
It uses the recovered typed V3a target, the clean train/validation artifacts,
three seeds, and 1,000 matched updates. Frozen Q-minus-policy battle-macro
regret deltas are −0.0069, +0.0120, and +0.0506; joint deltas are +0.0320,
−0.0472, and +0.0144. No arm has a confidence-bound upper limit below zero,
and neither arm meets the all-seed switch/orientation/opponent criteria. Keep
both arms disconnected from reranking and live play. The joint seed-0 and
seed-1 tactical audits now resolve move names, target labels, PP/disabled
state, priority, item, ability, types, boosts, HP, and relevant target context:

* `.../joint/seed_0/tactical_decision_audit.{json,md}`
* `.../joint/seed_1/tactical_decision_audit.{json,md}`

The next scaling driver is `scripts/run_counterfactual_q_scaling_v2.py`. It
selects independent battle subsets under multiple selection seeds and records
both fixed-update (`compute_matched`) and early-stopped (`converged`) regimes.
Its dry-run contract is exercised in
`models/experiments/counterfactual_q_scaling_v2_fresh_dry_run/`; 2x/4x remain
explicitly unavailable with the current 48-battle train artifact.

### Exact-choice audit, mirror controls, and move-only screen (2026-08-31)

The tactical resolver now treats the recorded Showdown choice as authoritative
for move identity and request-slot ordering.  It maps the current request move
slot to the canonical action vocabulary and asserts a canonical round trip;
switch choices resolve against roster positions 1--6.  Consequently an action
such as `move 4, move 2 +2` is no longer interpreted as two canonical move
slots.  The regenerated joint seed-0 and seed-1 audits include resolved move
names, target labels, PP/disabled state, priority, items, abilities, types,
boosts, HP, and target context.  Synthetic coverage for the Swampert/Venusaur
request-slot example lives in `tests/test_counterfactual_decision_audit.py`.

The completed ablation report is explicitly bound to the fresh validation
recollection report
`models/experiments/counterfactual_general_team_q_medium_validation_v3_recollected/recollection_report.json`.
It records 6,024 validation rows and 5 censored rows (0.083%), rather than a
null censor rate.  `scripts/refresh_counterfactual_q_ablation_report.py` can
rebind an already-completed report atomically when a collection report is
published after training; future ablation/confirmation runners autodetect a
recollection report before older recensor/collection reports.

The new `scripts/audit_counterfactual_mirror_controls.py` separates same-side
determinism, one-turn fixed-choice lockstep, and common-random-number outcome
distributions.  The 8-source/16-seed diagnostic is
`models/experiments/counterfactual_mirror_controls_v3/mirror_controls_report.json`:
same-side outcome replay is exact for 8/8 rows, while one-turn normalized
state/request parity remains 0/8 (post-turn first-person packets match 6/8),
so dynamic side symmetry is still a diagnostic failure and not a promotion
gate.  The signed outcome mean is -0.095 with a battle/state bootstrap interval
of [-0.349, 0.159]; censored draws remain explicit.  The harness records first
divergence categories and does not connect any result to Q reranking, PPO, or
live play.

`scripts/run_counterfactual_q_scaling_v2.py` now accepts and defaults to the
`joint` representation arm in addition to `frozen` and `partial`; its dry-run
contract includes all three modes.  Before scaling, the ordinary-move hybrid
screen was run with the recovered typed V3a target, fresh recollections, joint
encoder, and three seeds:
`models/experiments/counterfactual_q_move_only_v1/move_only_q_report.json`.
Q was evaluated only on two-move ordinary requests; V3a remains authoritative
for forced and voluntary switching.  Only one of three seeds improved
battle-macro regret, the mean regret delta was +0.014 (higher is worse), and
all seed confidence intervals crossed zero.  The hybrid therefore remains
disconnected from reranking, live play, and the deferred scaling curve.

### Mirror invariant and terminal-label reliability (2026-08-31)

The mirror control now compares agent-perspective outcomes with the correct
invariant: `mirrored_agent_return - original_agent_return = 0`.  The prior
sum invariant was wrong because `mirror_source` swaps both the physical
learner side and `agent_side`.  The corrected run is
`models/experiments/counterfactual_mirror_controls_v4/mirror_controls_report.json`.
It covers eight sources and sixteen future seeds: same-side replay is exact
for 8/8, 126 paired terminal outcomes are usable, two pairs are censored, and
the return-difference mean/95% bootstrap interval is `0.222 / [0.000, 0.444]`.
Dynamic side symmetry remains a diagnostic failure, not a promotion gate.

The report retains bounded JSON-pointer diffs for normalized state, request,
event, and rebuilt model packets.  Categories distinguish battle-semantic
differences, serialization bookkeeping, request bookkeeping/order, and
model-packet observed differences.  The two post-turn packet mismatches both
include the model-visible `/request_type` transition from `wait` to `move`;
one additionally changes masks/tokens.  This isolates the direct packet
problem from internal Showdown request bookkeeping.

Run `scripts/audit_counterfactual_label_reliability.py` before another Q model.
It splits common future seeds into two halves, reports best/selected-action
agreement, cross-half regret, rank correlation, Monte Carlo gap uncertainty,
and compares V3a with MaxDamage continuation labels by orientation, request,
and target pattern.  The fresh validation report is
`models/experiments/counterfactual_label_reliability_v1/label_reliability_report.json`:
207/222 groups are rankable, selected-action agreement is 0.685, mean
cross-half regret is 0.185, only 13.8% of top gaps clear 95% uncertainty, and
V3a-vs-MaxDamage mean rank correlation is about −0.007.  Move-only validation
is similarly inconclusive (selected agreement 0.656, cross-half regret 0.206,
rank correlation 0.010).  Best-set agreement is tie-inflated.  The report sets
`recommended_scaling_screen=false`; collect bounded additional common seeds or
dense one-turn labels before attempting the 12/24/48-battle scaling curve.

### Synchronized mirror boundary (2026-08-31)

The mirror runner now advances each clone through side-specific `wait`
requests with bounded simulator auto-commits before comparing the next
agent-facing boundary.  It records and checks turn, request type, forced-switch
flags, and terminal status.  The latest report is
`models/experiments/counterfactual_mirror_controls_v6/mirror_controls_report.json`.
All 8/8 clones synchronized; 7/8 reached the same actionable boundary.  The
remaining pair is an explicit terminal-vs-move boundary divergence (turn 9
terminal versus turn 10 move), not a packet comparison.

Packet parity is now evaluated only on comparable boundaries: 7 rows were
comparable and 6/7 matched (85.7%); the one substantive mismatch has token
differences and no longer reflects the old `wait`→`move` bookkeeping artifact.
Full normalized state/request parity remains 0/8, and the corrected
mirrored-minus-original return mean/95% interval remains `0.222 / [0.000,
0.444]`.  Dynamic symmetry is therefore still unresolved and remains
diagnostic only.

### Bounded terminal-label seed-resolution canary (2026-08-31)

The mirror reward invariant is now equal-perspective (`mirrored - original =
0`), and the synchronized-boundary control no longer counts a wait-to-move
bookkeeping transition as a packet failure.  The bounded reliability runner is
`scripts/run_counterfactual_seed_resolution.py`.  It freezes the recovered
typed V3a target from `config/counterfactual/policy_registry_v2.json`, uses
only the shared canonical candidate surface for V3a and simulator-native
MaxDamage, and keeps the continuation policies separate.  It reuses four
existing seeds, adds seeds 4--15 to every shared action for 24 stratified
validation sources, then adds seeds 16--31 only to unresolved top/runner-up
action pairs.  No Q training, reranking, PPO, or live integration is invoked.

The completed artifact is
`models/experiments/counterfactual_seed_resolution_v1/seed_resolution_report.json`
with the curve plot in `seed_resolution_curve.png`.  It contains 3,904 rows
(1,104 reused, 2,256 phase-one additions, and 544 adaptive additions), 24
sources, and 188 shared source/policy/action groups.  At 16 seeds the
move-state selected-action agreement is 73.3%, cross-half regret is 0.036, and
only 26.7% of top gaps clear the paired 95% uncertainty threshold.  The
proposed 85% / 0.08 / 50% gate therefore fails.  At 32 seeds the adaptive
top/runner pair analysis is explicit rather than silently dropping move groups:
10 move groups are rankable, selected-action agreement is 50.0%, cross-half
regret is 0.069, and 12.5% of gaps clear the paired 95% uncertainty threshold.
This is a tie-resolution diagnostic, not a full-candidate-surface estimate.
Per-policy curves are reported separately for V3a and MaxDamage, as are
orientation, request-type, and target-pattern summaries.

The result confirms that broader Q collection should remain parked: terminal
labels are still not reliable enough for promotion.  If additional bounded
seeds do not materially improve the move gate, use exact one-turn simulator
outcomes (damage/HP, faint, status, field, order, switch/pivot, and next
request) as the next representation target rather than extending terminal
rollouts or scaling Q.

Focused and full verification after this canary: **764 passed, 10 skipped**.

To reproduce the bounded run from the repository root:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/run_counterfactual_seed_resolution.py --forks models/experiments/counterfactual_general_team_q_medium_validation_v3_recollected/forks.jsonl --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json --policy-registry config/counterfactual/policy_registry_v2.json --simulator-root ..\pokemon-showdown --pin config/simulator/pokemon_showdown.json --source-count 24 --selection-seed 20260831 --horizon 48 --wall-clock-cap 60 --policy-device cpu --canary-id seed_resolution_v1 --out-dir models/experiments/counterfactual_seed_resolution_v1
```

### Dense decision-transition canary and action-conditioned dynamics (2026-08-31)

The terminal-rollout Q branch is now closed for promotion experiments.  Its
32-seed resolution study did not produce stable ordinary-move rankings, so the
next supervision unit is a versioned dense decision transition: commit one
exact joint Showdown choice and advance to the next comparable agent-facing
decision boundary (or terminal state).

`src/doubles/rl/dense_transition.py` defines schema 1 and target-contract
hash `1477535325f822e3c37a492d25cbb4bfc52ea2aa64f1c95f3a1c653efebcfca8`.
Each transition stores both canonical slot IDs and exact Showdown choice
strings, the full source packet, both sides' semantic actions, future PRNG
seed, team/family provenance, simulator commit and generated `dist` hash.
Targets are roster-position/entity aware and include exact HP/damage/healing,
faints, statuses, boosts, active/switch/pivot events, executed move targets
and order, failures/Protect/immunity, field changes, next request type,
turn gap, and terminal status.  `load_dense_artifact` validates the JSONL
hashes and target contract without a handwritten state index.

The fresh canary is
`models/experiments/dense_decision_canary_v2/`.  It contains 48 stratified
source states from 12 families, both orientations (25 p1 / 23 p2), 1,840
transitions, and two continuation strata (recovered typed V3a and simulator
MaxDamage).  Same-side replay is exact for 460/460 representative checks;
fresh side-swapped derived-target parity is 8/8 structural and 8/8 numeric.
The manifest status is `ready_for_dynamics`; promotion remains explicitly
disconnected from live play, simulator reranking, PPO, and terminal Q.

Reproduce the bounded collection with:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/collect_dense_decision_transitions.py --forks models/experiments/counterfactual_general_team_q_medium_validation_v3_recollected/forks.jsonl --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json --policy-registry config/counterfactual/policy_registry_v2.json --simulator-root ..\pokemon-showdown --pin config/simulator/pokemon_showdown.json --source-count 48 --max-actions 8 --future-seeds 4 --selection-seed 20260831 --policy-device cpu --wall-clock-cap 30 --mirror-count 8 --out-dir models/experiments/dense_decision_canary_v2
```

The action-conditioned model is `src/doubles/rl/dense_dynamics.py` and the
trainer is `scripts/train_dense_dynamics.py`.  The model keeps learner and
opponent slot-A/slot-B actions separate and consumes both semantic feature
vectors and categorical species/move IDs.  The trainer compares `frozen`,
`partial`, and `joint` state encoders, performs family-isolated splitting, and
always reports zero-action and shuffled-action validation ablations.  On this
small 12-family canary, the deterministic hash split leaves one validation
family (96 rows), so these numbers are a plumbing/conditioning diagnostic,
not a promotion estimate.  The joint seed-0 diagnostic achieved validation
immediate-ranking regret 0.493 and hit rate 0.25; removing action inputs
increased regret to 0.586.  Frozen and partial controls likewise overfit the
training rows and show materially worse zero-action validation ranking.  A
tiny eight-row overfit passed for all three modes.  The action ablations show
that the target is action-dependent, but the validation sample is too small
to select an encoder mode.

Reproduce the canary diagnostics with, for example:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/train_dense_dynamics.py --artifact models/experiments/dense_decision_canary_v2 --out-dir models/experiments/dense_dynamics_canary_v1 --encoder-mode joint --seed 0 --epochs 20 --max-updates 250 --batch-size 64 --lr 1e-3 --device cuda --tiny-overfit --overfit-count 8 --overfit-updates 100
```

The current gate is intentionally conservative: expand the collector only
after a larger family-isolated artifact, stronger comparable-boundary mirror
coverage, and action-conditioned validation targets are available.  Do not
connect this model to live capture or bounded reranking yet.

### Dense transition contract v2 and medium-corpus gate (2026-09-01)

The dense transition implementation is now schema 2.  Its target contract
hash is `648c6d6f1b660ac680efc145a165395a085c15a226fa927800b988f07ef03083`.
Targets are agent-relative (six roster positions for the agent followed by
six for the opponent), carry explicit presence/eligibility masks, separate
new faint events from already-fainted state, retain residual HP, and preserve
all seven boost dimensions.  Executed moves, order, failures, Protect,
immunity, pivots, and field-change categories are supervised event targets.

`scripts/run_counterfactual_general_team.py` now materializes two-sided,
family-isolated schedules and records scheduler-bound learner/opponent team
and family provenance on every source and fork row.  The medium collection
gate uses 256 train sources from at least 50 train families and 96 validation
sources from at least 20 validation families; holdout families remain sealed.
`scripts/collect_dense_decision_transitions.py` rejects split violations,
stale candidate/action records, and failed same-side replay checks.  Its
action controls are legal within-source permutations with the learner and
opponent sides shuffled independently.

The trainer loads the recovered typed V3a encoder by default and supports
frozen, partial-final-block, joint, and compact diagnostic modes.  Validation
reports copy-state/zero-change baselines, affected-entity MAE, event Brier
scores, request macro-F1, and source/family-macro immediate ranking regret.
All dense dynamics artifacts remain disconnected from live capture, PPO,
terminal Q, and simulator reranking until unseen-family gates pass.

### Dense transition contract v2 and medium-corpus gate (2026-09-01)

The dense transition implementation is now schema 2.  Its target contract
hash is `648c6d6f1b660ac680efc145a165395a085c15a226fa927800b988f07ef03083`.
Targets are agent-relative (six roster positions for the agent followed by
six for the opponent), carry explicit presence/eligibility masks, separate
new faint events from already-fainted state, retain residual HP, and preserve
all seven boost dimensions.  Executed moves, order, failures, Protect,
immunity, pivots, and field-change categories are supervised event targets.

`scripts/run_counterfactual_general_team.py` now materializes two-sided,
family-isolated schedules and records scheduler-bound learner/opponent team
and family provenance on every source and fork row.  The medium collection
gate uses 256 train sources from at least 50 train families and 96 validation
sources from at least 20 validation families; holdout families remain sealed.
`scripts/collect_dense_decision_transitions.py` rejects split violations,
stale candidate/action records, and failed same-side replay checks.  Its
action controls are legal within-source permutations with the learner and
opponent sides shuffled independently.

The trainer loads the recovered typed V3a encoder by default and supports
frozen, partial-final-block, joint, and compact diagnostic modes.  Validation
reports copy-state/zero-change baselines, affected-entity MAE, event Brier
scores, request macro-F1, and source/family-macro immediate ranking regret.
All dense dynamics artifacts remain disconnected from live capture, PPO,
terminal Q, and simulator reranking until unseen-family gates pass.
