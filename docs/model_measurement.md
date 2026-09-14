# Trustworthy model measurement

Regulation MC is the authoritative evaluation distribution. Regulation MB replay
corpora remain available as rehearsal data, but they are not the current ranked
format. Regulation MA stays optional pretraining only.

## Why the old measurement was optimistic

The old trainer randomly split individual turn samples. A single replay emits
samples for both players, adjacent turns, and forced switches, so closely related
battle states could land on both sides of the split. The new split assigns the
whole `replay_id` using `sha256(seed:replay_id)`. This has three useful properties:

- no replay can cross train, validation, or test;
- rerunning the recipe produces the same assignment;
- adding new replays does not reshuffle existing battles.

Each generated manifest fingerprints the exact mmap manifests, replay metadata,
and every token/action/mask array. It also records the observation schema,
typed-vocabulary hash, mechanics flag, parser version, and evaluator version.
Training and evaluation stop if that lineage changes beneath the saved indices.

## Refresh and build Regulation MC

Run from the repository root in conda environment `PokemonChampBot`:

```powershell
conda activate PokemonChampBot
python scripts/scrape_replays.py `
  --target 20000 `
  --out data/raw_logs/reg_mc `
  --prefer-new `
  --battle-format gen9championsvgc2026regmc

python scripts/build_bc_mmap.py `
  --input data/raw_logs/reg_mc `
  --out data/processed/bc_reg_mc_mmap
```

For the mechanics-aware V3b experiments, build the clean typed corpus from the
same logs and bind it to the corrected vocabulary:

```powershell
python scripts/build_bc_mmap.py `
  --input data/raw_logs/reg_mb `
  --out data/experiments/reg_mb_typed_v3/bc_reg_mb_typed_mmap `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --mechanics-encoding
```

If arrays already exist from an earlier typed build, backfill roster metadata
without reparsing tensors, then rebuild the measurement manifest:

```powershell
python scripts/backfill_roster_metadata.py `
  --mmap-dir data/experiments/reg_mb_typed_v3/bc_reg_mb_typed_mmap `
  --raw-logs data/raw_logs/reg_mb

python scripts/build_measurement_splits.py `
  --recipe config/datasets/reg_mb_typed_measurement_v3.json `
  --out data/measurements/reg_mb_typed_v3
```

If a chunked build is interrupted, `--resume` now refuses to append chunks
whose contracts or array hashes do not match the requested representation.

The raw archive also contains the legacy MA logs at the top level.  To make a
contract-compatible optional corpus, use the same MB vocabulary/mechanics
flags and select only those files with the input glob (the output is ignored by
git because it is large):

```powershell
python scripts/build_bc_mmap.py `
  --input data/raw_logs `
  --glob '*regma*.log' `
  --out data/experiments/reg_ma_typed_v1/bc_reg_ma_typed_mmap `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --mechanics-encoding

python scripts/backfill_roster_metadata.py `
  --mmap-dir data/experiments/reg_ma_typed_v1/bc_reg_ma_typed_mmap `
  --raw-logs data/raw_logs
```

Then point a copied measurement recipe at that MA mmap, regenerate its
optional `pretrain` indices, and run `scripts/run_ma_ablation.py`.  This keeps
MA source-labelled and makes the 10/50/100% ratios comparable to MB rows.

The scraper resumes through `data/raw_logs/reg_mb/manifest.json`, rejects a
different format in the same directory, and writes its manifest atomically.
Choose a new raw-data directory when a new regulation arrives.

## Create the fixed split manifest

The current tracked recipe is `config/datasets/reg_mb_typed_measurement_v3.json`. Its
default build includes MB only:

```powershell
python scripts/build_measurement_splits.py `
  --recipe config/datasets/reg_mb_typed_measurement_v3.json `
  --out data/measurements/reg_mb_typed_v3
```

To additionally index legacy MA for a transfer-learning experiment:

```powershell
python scripts/build_measurement_splits.py `
  --recipe config/datasets/reg_mb_measurement_v2.json `
  --out data/measurements/reg_mb_v2_with_legacy `
  --include-optional
```

The legacy source receives one split named `pretrain`; it cannot contribute to
MB validation or test. When a new regulation arrives, copy the recipe, make the
new regulation authoritative, and list MB/legacy MA as optional `pretrain` sources.

The measured ablation used the optional source as a 10% replay-grouped
pretraining slice while keeping MB as the only validation distribution:

```powershell
python scripts/train_bc.py `
  --measurement-manifest data/measurements/reg_mb_v2_with_legacy/manifest.json `
  --measurement-source reg_mb `
  --pretrain-source reg_ma_legacy `
  --pretrain-fraction 0.1 `
  --init-model models/experiments/contract_migrated/bc_reg_mb_policy_v3a_pos_w1_5_contract.pt
```

The default recipe still excludes legacy MA, and the source remains labelled `MA` in
manifests rather than being renamed to MB.

## Train and compare models

Train with the fixed MB train and validation sets:

```powershell
python scripts/train_bc.py `
  --measurement-manifest data/measurements/reg_mb_v2/manifest.json `
  --measurement-source reg_mb `
  --out checkpoints/bc_reg_mb_candidate.pt
```

Score candidates on validation during model iteration:

```powershell
python scripts/evaluate_bc_measurement.py `
  --model checkpoints/bc_reg_mb_candidate.pt `
  --manifest data/measurements/reg_mb_v2/manifest.json `
  --split validation `
  --out data/measurements/reg_mb_v2/reports/candidate_validation.json
```

Use `--split test` only for milestone decisions after model choices are frozen.
Reports bind the metrics to both a model SHA-256 and dataset metadata SHA-256.

The primary comparable metrics are raw slot top-1, raw joint top-1, slot NLL,
and raw illegal-prediction rate. Masked metrics are also reported as diagnostics,
but they are explicitly labelled teacher-conditioned because the stored slot-1
mask is conditioned on the logged slot-0 action.

## Initial MB baseline (2026-08-23)

The first sealed corpus contains 108,046 examples from 6,152 MB replays. With
seed `20260823`, the replay counts are 4,925 train, 610 validation, and 617 test;
all index overlap counts are zero. Its metadata fingerprint is
`ac99475eaead710c2381a7f29f59a63670034ca8268f15eb329c32eeed9dcb2a`.

Checkpoint `models/bc_transformer_latest.pt` (SHA-256
`0599d9658504ce2b0977c7cd6ef2feb785f601c47b4338cb93388d71cad05867`)
establishes this baseline:

- validation: 30.01% raw slot top-1, 7.92% raw joint top-1, 2.016 slot NLL,
  and 34.29% raw illegal predictions;
- test (one-time initial anchor): 29.58% raw slot top-1, 7.34% raw joint
  top-1, 2.032 slot NLL, and 34.32% raw illegal predictions.

Use validation for the upcoming model experiments. Do not read test again until
the next predeclared milestone.

## Step 2: legality-aware objective experiment (2026-08-23)

Ordinary cross-entropy for a legal logged action can be decomposed exactly:

```text
raw_nll = legal_choice_nll + illegal_mass_nll
illegal_mass_nll = -log P(any legal action)
```

`scripts/train_bc.py` now exposes `--illegal-mass-weight`. Weight `1` exactly
recovers the historical raw cross-entropy objective; values above `1` increase
the pressure to move probability mass off illegal actions. It also supports an
optional `--illegal-rank-weight`, which directly penalizes the highest illegal
logit outranking the highest legal logit. The implementation lives in
`src/core/training/bc_objective.py`.

The experiment warm-started every candidate from the exact initial checkpoint,
then held the MB replay splits, seed (`20260823`), batch order, learning rate
(`2e-5`), batch size (`512`), maximum epochs (`8`), and patience (`3`) fixed.
Checkpoint selection used each run's weighted validation loss. The sealed test
split was not evaluated.

| Candidate | Raw slot top-1 | Raw joint top-1 | Raw slot NLL | Raw illegal |
|---|---:|---:|---:|---:|
| Initial checkpoint | 30.01% | 7.92% | 2.016 | 34.29% |
| MB fine-tune, mass weight 1 | **32.22%** | **8.49%** | **1.917** | 31.18% |
| Mass weight 1.5 | 31.59% | 7.81% | 1.928 | 28.28% |
| Mass weight 2 | 31.13% | 7.57% | 1.948 | 25.93% |
| Mass weight 4 | 29.26% | 6.81% | 2.065 | **21.26%** |
| Mass weight 1 + rank weight 0.5 | 30.92% | 7.87% | 1.932 | 26.83% |

This is a real but non-free tradeoff. MB fine-tuning with the historical
objective is the strongest general model. Mass weight `1.5` is the recommended
legality-focused candidate: it crosses a useful working target of less than 30%
raw illegal predictions while retaining better raw slot accuracy and NLL than
the initial checkpoint. Weight `4` is rejected because its legality gain costs
too much expert-action accuracy. The direct rank term did not improve this
frontier under the fixed checkpoint rule, so it remains available for research
but is not the default recommendation.

Reproduce the recommended candidate from PowerShell:

```powershell
python scripts/train_bc.py `
  --measurement-manifest data/measurements/reg_mb_v1/manifest.json `
  --measurement-source reg_mb `
  --init-model models/bc_transformer_latest.pt `
  --illegal-mass-weight 1.5 `
  --seed 20260823 `
  --epochs 8 `
  --patience 3 `
  --batch-size 512 `
  --lr 2e-5 `
  --out models/experiments/bc_reg_mb_legal_w1_5.pt `
  --checkpoint-dir models/checkpoints/reg_mb_legal_w1_5 `
  --training-log-dir logs/bc_training/reg_mb_legal_w1_5 `
  --skip-post-eval
```

Canonical validation reports are under
`data/measurements/reg_mb_v1/reports/`. The selected legality candidate is
`bc_reg_mb_legal_w1_5_validation.json`; its model SHA-256 is
`8a2b131adad73b26e8dafd778abdac09bfc5639a12cd0448206f88f61d563af1`.

## Policy V2a: legal joint-action scorer (2026-08-23)

The doubles decoder now scores every legal pair with the existing independent
heads:

```text
score(a0, a1) = slot0_logits[a0] + slot1_logits[a1]
```

For each proposed slot-A action, slot B is re-masked for same-switch,
one-mega-per-turn, double-pass, targeting, and live/server constraints. This
replaces the previous greedy `slot A -> re-mask -> slot B` choice in Showdown,
replay/log, and CV-live inference without changing checkpoint architecture. The
shared implementation is `src/doubles/battle/joint_action_scorer.py`.

The stored slot-B training mask is conditioned on the logged slot-A action, so
it cannot honestly evaluate this decoder by itself. The dedicated evaluator
reparses each source replay, reconstructs independent base masks, and refuses a
row unless its metadata, actions, and token tensor exactly match the sealed mmap
row. It also refuses the test split unless `--allow-test` is explicit:

```powershell
python scripts/evaluate_joint_decoder.py `
  --model models/experiments/bc_reg_mb_legal_w1_5.pt `
  --manifest data/measurements/reg_mb_v1/manifest.json `
  --source reg_mb `
  --split validation `
  --raw-logs data/raw_logs/reg_mb `
  --out data/measurements/reg_mb_v1/reports/bc_reg_mb_legal_w1_5_joint_decoder_validation.json
```

All 10,516 validation samples from 610 replays passed exact reparse
verification. With the partial force-switch correction described below, the
additive scorer changes 59 decisions (0.56%) and reaches 44.45% slot top-1 and
16.25% joint top-1, versus 44.13%/16.25% for greedy legal decoding. This
completes the checkpoint-compatible legal joint scorer, but it also rejects the
hypothesis that greedy decoding is a major joint-accuracy bottleneck.
Policy V2b should therefore learn pair interaction—either an autoregressive
slot-B head conditioned on slot A or a learned joint reranker—rather than add
more hand-designed additive decoding logic.

## Policy V2b: autoregressive slot interaction (2026-08-23)

V2b keeps the shared Transformer and slot-A head, then conditions slot B on the
candidate slot-A action through a residual MLP:

```text
slot0 logits = head0(state)
slot1 logits = head1(state + residual_mlp(state, embedding(slot0 action)))
```

The residual output layer starts at zero, so upgrading a V1 checkpoint initially
reproduces its logits exactly. Training teacher-forces the logged slot-A action;
inference evaluates the conditional slot-B distribution for every legal slot-A
candidate and maximizes normalized `log P(a0) + log P(a1 | a0)`. Old checkpoints
remain loadable and continue using the V2a additive scorer.

The controlled run changed only the architecture flag relative to the weight
`1.5` experiment: same original checkpoint, MB rows, seed, batch order, learning
rate, batch size, epochs, and stopping rule.

```powershell
python scripts/train_bc.py `
  --measurement-manifest data/measurements/reg_mb_v1/manifest.json `
  --measurement-source reg_mb `
  --init-model models/bc_transformer_latest.pt `
  --slot1-conditioned `
  --illegal-mass-weight 1.5 `
  --seed 20260823 `
  --epochs 8 `
  --patience 3 `
  --batch-size 512 `
  --lr 2e-5 `
  --out models/experiments/bc_reg_mb_policy_v2b_w1_5.pt `
  --checkpoint-dir models/checkpoints/reg_mb_policy_v2b_w1_5 `
  --training-log-dir logs/bc_training/reg_mb_policy_v2b_w1_5 `
  --skip-post-eval
```

Exact reconstructed-mask validation gives the meaningful end-to-end comparison:

| Decoder/model | Legal slot top-1 | Legal joint top-1 | Decisions changed vs greedy |
|---|---:|---:|---:|
| V1 weight 1.5 + additive V2a | 44.45% | 16.25% | 0.56% |
| V2b conditional + greedy A-first | 45.01% | 17.89% | — |
| V2b conditional + autoregressive joint | **45.07%** | **18.09%** | 13.38% |

V2b therefore improves over the comparable V1 legality candidate by 0.61
percentage points slot top-1 and 1.85 points joint top-1. Most of the gain comes
from learned conditioning; normalized joint search adds another 0.20 joint
points over greedy conditional decoding. The selected checkpoint SHA-256 is
`c71f044e5c27b2d182c5fac55cbd50fdb4df7f46199424571dc860b45a21e962`.

### Repeat seed and saved-live shadow gate (2026-08-23)

An independent repeat changed only the seed from `20260823` to `20260824`.
It warm-started from the same original checkpoint and used the same MB rows,
objective, batch size, learning rate, epoch budget, and exact reconstructed-mask
evaluator. The validation gain reproduced:

| Checkpoint | Legal slot top-1 | Legal joint top-1 | Delta joint vs V1 |
|---|---:|---:|---:|
| V1 weight 1.5 + additive V2a | 44.45% | 16.25% | — |
| V2b seed `20260823` | **45.07%** | **18.09%** | +1.85 pp |
| V2b seed `20260824` | 44.79% | 17.84% | +1.60 pp |

The repeat checkpoint SHA-256 is
`33c1405a5650366fd6bb1a5eea33c92078c986d58bb93303e9a0bc019297b80c`.
Its bound evaluator report is
`bc_reg_mb_policy_v2b_w1_5_seed_20260824_joint_decoder_validation.json`.

`scripts/compare_saved_live_policies.py` then replayed 136 exact captured live
model inputs from five deploy sessions—128 ordinary turns and 8 force-switch
decisions—without opening the game or sending taps. V2b seed `20260823` differs
from the V1 weight-1.5 candidate on 69/136 joint decisions (50.74%) and 81/272
slots (29.78%). Most changed slots are move-to-move changes (66/81); no captured
force-switch choice changes. The two V2b seeds differ on 24/136 joint decisions
(17.65%) and 31/272 slots (11.40%).

These saved contexts have no overlapping expert corrections. Historical policy
previews are drift references, not quality labels, so disagreement cannot be
called an improvement or regression. The reports are
`bc_reg_mb_v2b_saved_live_shadow.json` and
`bc_reg_mb_v2b_seed_stability_saved_live_shadow.json` under the measurement
report directory, with per-decision JSONL companions.

Conclusion: V2b passes the repeat-seed validation gate and seed `20260823`
remains the provisional candidate, but its substantial live-context behavior
change should be reviewed in observe-only live shadow before replacing the
production checkpoint. Keep the sealed test closed until that qualitative gate
is satisfied.

## Supervision V1: replay, rating, outcome, and reviewed corrections (2026-08-24)

Supervision experiments are train-only. They do not change the replay-grouped
validation/test indices, validation weighting, evaluator, model architecture,
or legal decoder. Seed-one V2b remains an unpromoted, immutable research
baseline; these experiments start from the same original production checkpoint
so their comparison with V2b changes only the training sampler.

The tracked recipe is `config/datasets/reg_mb_supervision_v1.json`. Its generated
manifest binds the exact train indices, measurement fingerprint, sampling-array
hash, and live-review-corpus hash. Each replay receives equal total sampling
mass. Within that replay, row weights use a bounded rating ramp (1.0 at 1350 to
1.5 at 1800+) and a bounded result multiplier (1.25 winner, 0.75 loser). Losing
rows are retained: a battle result is a noisy quality hint, not proof that every
winner action was correct.

Reviewed live corrections are accepted only when the review row contains the
exact saved `(39, 25)` model input, both 107-entry masks, canonical corrected
actions, and those actions are legal under the saved masks. When available,
they receive a recipe-bounded sampling share; otherwise the share collapses to
zero. The historical Supervision V1 experiment used a 235-row corpus with zero
train-ready corrections, so no unlabeled live decision entered that experiment.

Build the lineage-bound manifest:

```powershell
python scripts/build_supervision_manifest.py `
  --recipe config/datasets/reg_mb_supervision_v1.json `
  --out data/measurements/reg_mb_v1/supervision_v1.json
```

Coverage is complete for the current MB train split: 86,516 rows from 4,925
replays, with zero missing logs, ratings, or results. The median source rating is
1506 (range 1350–1906), and the resulting effective sample size is 71,145.

The controlled candidate used the same original checkpoint, architecture flag,
seed, objective, batch size, learning rate, epoch budget, and stopping rule as
seed-one V2b, adding only `--supervision-manifest`:

```powershell
python scripts/train_bc.py `
  --measurement-manifest data/measurements/reg_mb_v1/manifest.json `
  --measurement-source reg_mb `
  --supervision-manifest data/measurements/reg_mb_v1/supervision_v1.json `
  --init-model models/bc_transformer_latest.pt `
  --slot1-conditioned `
  --illegal-mass-weight 1.5 `
  --seed 20260823 `
  --epochs 8 `
  --patience 3 `
  --batch-size 512 `
  --lr 2e-5 `
  --out models/experiments/bc_reg_mb_policy_v2b_supervision_v1.pt `
  --checkpoint-dir models/checkpoints/reg_mb_policy_v2b_supervision_v1 `
  --training-log-dir logs/bc_training/reg_mb_policy_v2b_supervision_v1 `
  --skip-post-eval
```

Exact reconstructed-mask validation result:

| Candidate | Legal slot top-1 | Legal joint top-1 |
|---|---:|---:|
| V2b seed `20260823` | **45.07%** | **18.09%** |
| V2b seed `20260824` | 44.79% | 17.84% |
| V2b + Supervision V1 seed `20260823` | 44.79% | 17.89% |

The first supervision candidate is valid but does not beat seed-one and is
therefore not promoted. Its result lies near normal seed variation, so it does
not yet establish whether the weighting signal is useful. Checkpoint SHA-256 is
`2d85e33a863ae7cf912a21d40876a1ca07d56aaaee8b26a56481b392d5519738`;
the bound report is
`bc_reg_mb_policy_v2b_supervision_v1_joint_decoder_validation.json`.
Production remains `models/bc_transformer_latest.pt`, seed-one V2b remains the
preferred research baseline, and the sealed test remains unopened.

### Separated supervision ablations and validation examples (2026-08-24)

Two further controlled runs separate the combined sampler while retaining the
same original checkpoint, seed, model, objective, and training schedule:

- Replay-only gives every replay equal total mass and otherwise weights all
  rows equally.
- Quality-only preserves natural replay length and applies only the bounded
  rating/outcome factors.

| Candidate | Legal slot top-1 | Legal joint top-1 |
|---|---:|---:|
| Seed-one V2b | **45.07%** | 18.09% |
| Replay-only | 45.01% | **18.19%** |
| Rating/outcome-only | 44.63% | 17.39% |
| Replay + rating/outcome | 44.79% | 17.89% |

Replay balancing trades -0.06 slot points for +0.10 joint points, which is too
small to distinguish from seed variation and does not justify promotion.
Rating/outcome weighting is the harmful component in this experiment and should
be dropped rather than made stronger. Seed-one remains the preferred research
baseline, production remains unchanged, and test remains sealed.

The inspection work also found an evaluator-only force-switch issue. Partial
replacement rows store the correct pre-choice mask, while reparsing observes the
state after the replacement and cannot reconstruct that mask. The evaluator now
uses exact stored masks only for partial force-switch rows; normal turns still
use independently reconstructed masks. This raises slot metrics but leaves
fully labelled joint metrics unchanged. It does not alter any checkpoint or live
decoder.

For human inspection, `scripts/inspect_validation_policies.py` produced 30
lineage-bound examples comparing seed-one and replay-only: five candidate gains,
five regressions, five both-wrong disagreements, five both-wrong agreements,
five both-correct decisions, and five forced replacements. Each includes the
battle state, logged action, both predictions, legal top-five joint actions, and
probabilities. The report is
`data/measurements/reg_mb_v1/reports/v2b_replay_only_validation_examples.md`
with a JSON companion. It is inspection-only: validation rows must never become
training supervision.

Among 6,008 fully labelled joint decisions, replay-only gains 123 decisions and
regresses 117 relative to seed-one; the models agree while wrong on 3,776 and
disagree while both wrong on 1,022. This churn with only six net additional
joint hits reinforces that replay-only is not a promotion candidate.

The live correction queue in `docs/live_decision_audit.md` is now restricted to
unreviewed decisions with exact saved model inputs. Genuine corrections from
that queue—not validation examples—are the next usable hard-example source.

### Endgame correction slice (2026-08-25)

The V6 live canary added two evidence-backed, exact, legal corrections from the
same lost battle: Matcha Gotcha instead of opening a five-turn Protect/Bulk Up
loop against a 12% Charizard, and Bitter Blade instead of the first of six
sole-survivor Protect turns. The rebuilt review corpus contains 290 decisions
and accepts exactly these two as train-ready; the four older reviews remain
useful evidence but lack saved model inputs.

Because two examples are too narrow for the older 10% mixture, use the new 1%
replay-balanced, quality-neutral recipe for the first controlled experiment:

```powershell
python scripts/build_supervision_manifest.py `
  --recipe config/datasets/reg_mb_supervision_endgame_v1.json `
  --out data/measurements/reg_mb_v1/supervision_endgame_v1.json
```

The generated manifest binds 86,516 MB training rows, 4,925 replays, the exact
review-corpus hash, and two accepted hard examples. Do not enlarge this slice or
open the sealed test based on two live decisions; first compare a candidate on
the unchanged validation split and the deterministic league no-progress gate.

Both predeclared diagnostic variants completed. The full controlled retrain
started from production exactly like the earlier V2b sampler experiments; the
surgical variant instead fine-tuned preferred V2b for three epochs at `2e-6`.

| Candidate | Legal slot top-1 | Legal joint top-1 | Saved-live joint drift | Corrected D12 |
|---|---:|---:|---:|---|
| Preferred V2b | **45.07%** | **18.09%** | baseline | Protect |
| Endgame full retrain | 44.80% | 18.03% | 48.9% | Bitter Blade |
| Endgame low-rate fine-tune | 44.81% | 17.89% | 18.4% | Bitter Blade |

Both candidates preserved the already-correct Matcha Gotcha/Protect action at
reviewed D7 and learned Bitter Blade at D12. This proves the correction path is
functional, but the validation regressions and broad unrelated action churn
reject both checkpoints. Their SHA-256 values are
`ee736ff60bc9a5ef6f664bcdf40a052f1497a7a25ee3cf5a36abe3cce476f1fa`
and `788d71400ebde852238d018cf152c5ef6f35e65537e1951d52330109b55385ca`.
Do not tune the same two examples further. The next useful model experiment
requires a wider set of exact reviewed endgame decisions, including positive
status/setup examples as controls, while keeping validation and test sealed.

## Model-capacity V3a: temporal representation (2026-08-27)

V3a adds learned within-frame-position (13 entries) and frame-age (3 entries)
embeddings at `d_model`. Both tables are zero-initialized, so a legacy V2b
checkpoint loads with identical logits before fine-tuning. BC and PPO now call
the same `VGCBehaviorCloner.encode_state` path; the previous duplicated PPO
encoder path could otherwise silently omit future representation changes.

The controlled runs warm-started the preferred V2b checkpoint and held the
Regulation MB manifest, legality objective, decoder, sampler, batch size,
learning rate, epoch budget, checkpoint rule, and measurement split fixed.
The sealed test split remains closed. Exact replay reconstruction verified all
10,516 validation rows across 610 replays for both candidates.

| Candidate | Seed | Legal slot top-1 | Legal joint top-1 | Decoder differences |
|---|---:|---:|---:|---:|
| Preferred V2b | 20260823 | 45.07% | 18.09% | baseline |
| V3a temporal | 20260823 | **46.67%** | **19.11%** | 9.01% |
| Preferred V2b repeat | 20260824 | 44.79% | 17.84% | baseline |
| V3a temporal repeat | 20260824 | **46.82%** | **19.32%** | 9.33% |

V3a therefore clears the predeclared representation gate: both seeds improve
legal joint accuracy by about 1.0–1.5 percentage points without a slot
regression. Raw validation illegal prediction fell to about 12.5–12.6% in the
training summaries, from about 24% for the V2b runs. These are validation
results, not a live-promotion decision; the candidate must still pass the
simulator/league gates before deployment.

Reports:

- `reports/bc_reg_mb_policy_v3a_pos_w1_5_validation.json`
- `reports/bc_reg_mb_policy_v3a_pos_w1_5_seed_20260824_validation.json`

An additional offline saved-live drift check compared the preferred V2b and
V3a checkpoints on 425 exact contexts (411 ordinary turns and 14 forced
replacements). V3a changed 220 joint decisions (51.76%) and 306 slots (36.0%).
This is checkpoint-drift evidence only: the captures have no expert labels and
the recorded policy preview is not a quality oracle. The report is
`reports/v3a_saved_live_drift.json`.

## Follow-on capacity experiments (2026-08-27)

The opt-in collision-free vocabulary and compact generic mechanics encoder are
implemented by `src/core/data/typed_vocab.py`, `scripts/build_typed_vocab.py`,
and the `--typed-vocab` / `--mechanics-encoding` parser flags. The corrected MB
v2 vocabulary has 1,610 species, 954 moves, 318 abilities, and 137 items with
zero reserved for unknown; level/gender suffixes and stringified usage metadata
are excluded. The earlier eight-epoch result (using the superseded dirty v1
artifact) reached
35.29% raw slot / 9.72% exact legal joint on validation, below V3a's
46.67% / 19.11%. This negative result is informative: changing categorical IDs
requires a longer cold-start or embedding transfer protocol. It is not a
deployment candidate.

The configurable size sweep is `scripts/run_model_size_sweep.py`; model size
and data fraction are now explicit `train_bc.py` arguments. A four-epoch,
full-data cold-start screen produced the following exact legal-joint results:
6.85M control 2.55% raw-joint screen, 11.1M medium 3.28% raw-joint / 9.05%
exact legal-joint, and the intended 29.6M large model 3.60% raw-joint / 9.32%
exact legal-joint.
The raw screen is included only to show early learning speed; the exact
decoder reports are authoritative. The run confirms
larger capacity learns faster, but it does not yet establish a converged gain.
The sweep report is `models/experiments/size_sweep_v1/sweep_report.json`.
The sweep command now defaults to a fixed matched 12-epoch/two-seed budget
(early stopping is opt-in with `--patience`); use `--epochs` and `--seeds` for
a deliberately smaller smoke run.

The sweep defaults to the clean typed/mechanics-aware MB corpus
(`reg_mb_typed_v3`) and scales the base learning rate by
`sqrt(256 / d_model)`. It records the effective rate, contract hash, and mmap
fingerprint for every candidate. Pass `--no-mechanics-encoding` and an
`--typed-vocab none` with an explicit legacy manifest only for a predeclared
ablation.

The offline value pilot is `scripts/train_offline_value.py`. With the V3a
encoder frozen, replay winner/terminal-turn returns for horizons 1, 4, and 16
are learnable (best validation V MSE 0.808 and Q MSE 0.802), while AWAC/CRR
behavioral action agreement remains 29–30%. This is a diagnostic foundation,
not a policy replacement; it needs transition-aware multi-step data before
being connected to PPO or live inference. Its report is
`reports/offline_value_v1.json`.

Keep bounded search disabled by default and keep the sealed test closed.

## Step 6–7: broader league and value-aware search foundation (2026-08-27)

`config/league/reg_mb_broad_v1.json` defines the broader PFSP population for
the simulator gate: the V2b parent, V3a temporal policy, medium and 30M
capacity checkpoints, pool exploiter, max-damage exploiter, and random
guardrail. The side-balanced gate ran 140 deterministic direct-simulator
battles (20 per member) and produced a 67.1% overall win rate with no
same-turn, wall-clock, or incomplete-evaluation failures. Promotion remained
blocked by 12 no-progress violations (worst streak: 29 turns), concentrated
in the medium-capacity and parent/temporal matchups. The report is
`models/league/search_eval/v6_broad_pfsp_gate_evaluation.json`.

The guarded one-ply escape was then measured separately. With all lookahead
triggers enabled, stalls fell to one (worst six turns), but overall win rate
fell to 63.6% and the parent matchup to 50.0%. Restricting it to the
no-progress trigger preserved the parent at 65.0% and again left one
violation, but win rate was 64.3% and the V3a/max-damage matchups remained
weak. These runs establish the escape as a diagnostic, not a promotion or
live-default policy.

Legacy PPO checkpoints saved before the temporal embeddings can be evaluated
through `src/doubles/rl/ppo_compat.py`; the compatibility loader skips only
the stale optimizer state after SB3's non-exact policy-load fallback. New
checkpoints should still load exactly and should be preferred for training.

Step 7 now has a safe value-aware extension point. `TacticalEvaluation.value`
and `BoundedLookaheadConfig.value_weight` let a future transition-aware Q/value
estimator contribute to one-ply ranking. The default weight remains zero, so
the measured damage proxy and all live safety gates are unchanged. The offline
pilot exports its frozen value heads to `models/experiments/offline_value_v1_heads.pt`.
The transition-aware pilot is `scripts/train_transition_value.py`. It now uses
the shared mechanics candidate encoder, twin Q heads, an expectile value head,
a Polyak target value network, and dense next-HP/damage/faint auxiliary
targets from adjacent encoded states; auxiliaries jointly update the encoder by
default (use `--freeze-encoder` only for the old frozen diagnostic). The held-out action-surface audit is
`scripts/evaluate_transition_ranking.py`; its behavioral rank is explicitly
diagnostic because replay logs do not contain counterfactual action outcomes.

Run the clean typed diagnostic explicitly with the foundation checkpoint:

```powershell
python scripts/train_transition_value.py `
  --model models/experiments/semantic_v3b_foundation/mb_typed_v2_2ep.pt `
  --manifest data/measurements/reg_mb_typed_v2/manifest.json `
  --source reg_mb_typed_v2 `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --out data/measurements/reg_mb_typed_v2/reports/transition_value_v2.json `
  --heads-out models/experiments/semantic_v3b_foundation/transition_value_v2_heads.pt
```

The default command remains a contract-bearing legacy-ID MB diagnostic for
backward-compatible smoke use; it does not change live inference.
The clean typed foundation artifacts are under
`models/experiments/semantic_v3b_foundation/` and
`data/measurements/reg_mb_typed_v2/reports/`. Do not enable value-weighted or
deeper search until repeated simulator rollouts demonstrate counterfactual
ranking ability.

### Transition artifact reproducibility

When `train_transition_value.py` jointly updates the BC encoder (the default),
the heads artifact contains a CPU `model_state_dict` and the SHA-256 of the
source BC checkpoint. `evaluate_transition_ranking.py` verifies that hash and
restores the saved encoder before constructing the Q/V heads. It refuses older
joint-training artifacts that omitted the encoder instead of silently ranking
with a mismatched representation. Frozen diagnostic artifacts remain readable,
but new runs should retain the saved model state for exact replay.

## Contract, semantic action, and legacy-MA ablation (2026-08-27)

`src/core/training/data_contract.py` and `scripts/annotate_mmap_manifests.py`
make array-level lineage explicit. New checkpoints include the same contract;
`scripts/migrate_checkpoint_contract.py` creates non-destructive,
contract-bearing copies of older references. `src/doubles/data/semantic_action.py`
defines the shared mechanics candidate vector plus categorical identity IDs,
while `src/core/model/semantic_policy.py` provides the opt-in candidate-centric
policy head. `train_bc.py --semantic-actions` wires that head into checkpointed
training, evaluation, and live inference; the production flat path remains the
default until a semantic model clears the validation and simulator gates.

For a compute-controlled legacy-MA study (MA ratios are relative to MB rows),
use:

```powershell
python scripts/run_ma_ablation.py `
  --manifest data/measurements/reg_mb_v2_with_legacy/manifest.json `
  --source reg_mb `
  --ma-source reg_ma_legacy `
  --ratios 0.1,0.5,1.0 `
  --seeds 20260827,20260828
```

The runner holds the optimizer update budget constant, evaluates only on MB
validation, and records paired replay-level bootstrap intervals. The existing
legacy-MA mmap is not contract-compatible with the typed/mechanics MB corpus;
rebuild the MA source with the same vocabulary before passing `--typed-vocab`.

Legacy MA was tested only as source-labelled pretraining. With a matched
three-epoch warm start and a 10% replay-grouped `reg_ma_legacy` slice, MB
validation moved from 23.22% to 23.38% exact legal-joint (49.94% to 50.22%
slot top-1) on the same 619-replay validation split. This is a small,
single-seed neutral-to-positive signal, not evidence for promotion; repeat at
multiple seeds and longer budgets before increasing the MA fraction. The full
comparison is `data/measurements/reg_mb_v2/reports/reg_ma_merge_ablation_v1.json`.

## 7M flat-versus-semantic architecture ablation (completed 2026-08-28)

Run the architecture gate before rebuilding or mixing the typed legacy-MA
corpus. `scripts/run_architecture_ablation.py` compares the conditioned flat
107-logit control with the candidate-centric semantic head at the same roughly
7M Transformer shape (`d_model=256`, six layers), authoritative MB rows,
optimizer budget, and seeds. It runs both the teacher-conditioned measurement
report and the exact deployed legal joint-MAP evaluator. The latter reports
switch-only accuracy as well as overall slot/joint accuracy; training summaries
also record optimizer updates, examples/second, and CUDA peak memory.

Dry-run the exact commands first:

```powershell
python scripts/run_architecture_ablation.py `
  --manifest data/measurements/reg_mb_typed_v3/manifest.json `
  --source reg_mb_typed_v3 `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --raw-logs data/raw_logs/reg_mb `
  --seeds 20260827,20260828 `
  --architectures flat,semantic `
  --max-updates 2000 `
  --dry-run
```

Run it without `--dry-run` after confirming the manifest/raw-log lineage. The
report is written to `models/experiments/architecture_ablation_7m_v1/`.
Tactical probes remain inspection-only. If an exact-manifest probe report is
available, pass it with `--probe-report`; the runner invokes
`scripts/evaluate_bc_probes.py` and records category/switch metrics without
turning those states into training rows or an automatic promotion gate.

The completed run found that semantic replacement reduced deployed joint and
switch accuracy slightly, worsened legal NLL, and was about 13.9x slower. Its
main gain was lower raw illegal top-1, which deployment masks already enforce.
The full report is
`models/experiments/architecture_ablation_7m_v1/architecture_ablation_report.json`.
Treat the conditioned flat policy as the current control; semantic actions are
retained as an optional residual experiment rather than a replacement.

### Typed-flat recovery and residual screen

Recover the learned V3a representation before measuring typed or semantic
changes. The migration copies the temporal encoder and flat autoregressive
heads exactly, maps each typed identity to its legacy MD5 bucket, and records
the source/vocabulary hashes in the output checkpoint:

```powershell
python scripts/recover_typed_flat.py `
  --source models/experiments/bc_reg_mb_policy_v3a_pos_w1_5.pt `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --mechanics-encoding `
  --out models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt
```

Then run the short residual screen. Every arm starts from that same flat
checkpoint, uses `final_logits = flat_logits + alpha * semantic_logits`, and
starts with `alpha=0`; the runner screens lower illegal-mass weights before any
long architecture or capacity run:

```powershell
python scripts/run_semantic_residual_screen.py `
  --flat-init models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --manifest data/measurements/reg_mb_typed_v3/manifest.json `
  --source reg_mb_typed_v3 `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --raw-logs data/raw_logs/reg_mb `
  --seeds 20260827,20260828 `
  --illegal-mass-weights 0,0.5,1.5 `
  --max-updates 500
```

The screen reports deployed legal-joint metrics, switch-only metrics, legal
NLL, throughput, peak memory, and the learned alpha. Do not promote a residual
from teacher-forced accuracy alone.

### Typed legacy-MA transfer study

Rebuild the MA logs with the exact MB typed/mechanics representation first:

```powershell
python scripts/build_bc_mmap.py `
  --input data/raw_logs `
  --glob '*regma*.log' `
  --out data/experiments/reg_ma_typed_v1/bc_reg_ma_typed_mmap `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --mechanics-encoding

python scripts/backfill_roster_metadata.py `
  --mmap-dir data/experiments/reg_ma_typed_v1/bc_reg_ma_typed_mmap `
  --raw-logs data/raw_logs

python scripts/build_measurement_splits.py `
  --recipe config/datasets/reg_mb_typed_ma_measurement_v1.json `
  --out data/measurements/reg_mb_typed_ma_v1
```

Compare 10% and 50% MA exposure first (100% is optional after the first two
ratios), always validating on authoritative MB and starting every recipe from
the recovered flat checkpoint:

```powershell
python scripts/run_ma_ablation.py `
  --manifest data/measurements/reg_mb_typed_ma_v1/manifest.json `
  --source reg_mb_typed_v3 `
  --ma-source reg_ma_typed_v1 `
  --typed-vocab config/datasets/reg_mb_typed_vocab_v2.json `
  --mechanics-encoding `
  --init-model models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt `
  --ratios 0.1,0.5 `
  --seeds 20260827,20260828
```

The runner holds optimizer updates constant, uses the conditioned legal
joint-MAP decoder, and records replay-paired bootstrap intervals. MA remains
source-labelled as legacy `MA` and never enters MB validation/test metrics.

Counterfactual Q collection is intentionally the next gate after choosing the
flat/residual/MA recipe. Sources and candidates are self-contained (no manual
state-hash-to-mmap index) and repeated future seeds are aggregated before
ranking. Follow the pinned state-fork workflow in
[`counterfactual_state_forks.md`](counterfactual_state_forks.md), train a
fork-supervised twin-Q with `scripts/train_counterfactual_q.py`, and validate
within-state rank/regret/calibration (including switch slices) with
`scripts/evaluate_counterfactual_ranking.py`. The evaluator reports policy-
logit and random baselines and bootstraps by source battle. Censored rollouts
are excluded from terminal-return labels; HP differential is diagnostic only.
Use Q only as a bounded reranker over the flat policy after it clears held-out
best-action regret. `scripts/run_counterfactual_micro_gate.py` is the
2×3×2 contract gate; `scripts/run_counterfactual_pilot.py` writes the bounded
64×6×4×2 (3,072 rollout) pilot. Use `--execute` with the pinned local
simulator to collect it, then split complete battles (not just source states)
with `scripts/split_counterfactual_forks.py` before the held-out ranking gate.
The corrected evaluator keeps the policy checkpoint untouched, validates Q
artifact lineage, and reports exact random expectations. Use
`scripts/run_counterfactual_cv.py` for five-fold battle-grouped salvage on an
existing corpus. Capacity sweeps should wait until that recipe is selected.

The CV report now publishes state-weighted and equal-weight battle-macro point
estimates separately, while all confidence intervals are bootstrapped by
source battle. It also contains a paired frozen-versus-joint comparison and
labels every ranking metric as measured on the collected candidate surface,
not the entire legal action space. Frozen Q is the primary arm; jointly
training the encoder is an ablation until it shows a consistent battle-level
benefit.

The orientation-balanced diversity canary is orchestrated by
`scripts/run_counterfactual_diversity_canary.py` using
`config/counterfactual/diversity_canary_v1.json`. The completed
`models/experiments/counterfactual_diversity_canary_v7/diversity_canary_report.json`
passed its structural coverage gate (four matchups, 16 battles, both
orientations, and all requested tactical strata). It contains 43 source
states and 1,760 fork rows, with 946 rows censored at the eight-turn cap;
censoring is explicit and excluded from terminal-return ranking. The canary's
opponent labels are currently built-in base-power and random continuations,
so V3a/historical/max-damage checkpoint-backed policies and the larger
128–256-battle unseen-team collection remain required before bounded reranking
or live/shadow evaluation.

### Final counterfactual confirmation gate

The frozen target is bound in
`config/counterfactual/policy_registry_v1.json` as
`bc_flat_7m_s20260827` (checkpoint SHA-256
`a0bc2593e53e6adb3f445b5269f820d68d3de601b2f290334570f66bae3a424a`). The
registry validates checkpoint/team hashes, decoder contracts, Regulation MB
authority, and orientation support. `ForkSample.policy_context` records the
effective agent/opponent policy identity and actual team hashes on new rows;
flat BC/PPO adapters can execute checkpoint continuations and top-K candidate
selection. The registry's `showdown_max_damage_v1` entry is deliberately not
implemented by the base-power heuristic.

The matched 8/16-turn coverage screen is
`models/experiments/counterfactual_horizon_canary_v1/horizon_canary_report.json`.
With the frozen target driving continuations, eight turns has 157/220 terminal
action groups and 14/43 rankable states (68.8% censoring), failing every gate.
Sixteen turns has 241/242 terminal groups and 39/47 rankable states (83.0%),
but its switch and forced-switch slices are only 60.0% and 66.7%, below the
70% requirement. The matched report remains `incomplete`; target binding is
exercised, while opponents are still built-in heuristics and actual
max-damage labels are absent. Do not expand to 128–256 battles or connect Q to
reranking/live play until the frozen target, V3a/historical, and actual
max-damage policy strata are executed and the coverage decision is repeated on
a sealed unseen-team split.

## Measurement rules

1. Do not tune architecture, hyperparameters, or stopping criteria on `test`.
2. Compare candidates using the same manifest fingerprint and validation split.
3. Report replay counts as well as sample counts.
4. Rebuild the manifest after rebuilding or extending the mmap corpus; never
   reuse indices after a lineage mismatch.
5. Keep cross-regulation data source-labelled and pretraining-only unless a new
   tracked recipe explicitly changes the authoritative regulation.
