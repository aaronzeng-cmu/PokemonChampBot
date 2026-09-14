# Team preview (bring-4 / leads)

Champions Regulation M-C uses **4 Pokémon per side** with Open Team Sheets. OTS shares species, items, abilities, and moves before you commit — **not** fixed roster slots 1–2 as leads. Any **4 of 6** is legal; the `/team` digit order sets who leads turn 1.

## Authoritative MB selector (2026-08-25)

The original `models/preview_model.pt` is a legacy checkpoint: it was trained
from the root replay collection before Regulation MB was made authoritative.
Do not use its old MA metrics to judge MB preview quality.

The corrected pipeline:

1. parses only `data/raw_logs/reg_mb` and labels the source `reg_mb`;
2. uses both player perspectives, while keeping both sides of a replay in the
   same stable SHA-256 train/validation group;
3. measures the legal output actually submitted (exact two-lead set, exact
   bring-four set, and exact joint selection), not six independent `> 0.5`
   threshold decisions;
4. decodes all 90 legal two-lead/four-brought configurations jointly, enforcing
   that both leads are in the brought set; and
5. maps missing CV sprites to padding and repairs the known ally roster before
   preview inference.

Rebuild and compare without replacing production:

```powershell
conda activate PokemonChampBot
python scripts/parse_teampreview.py --format doubles `
  --input data/raw_logs/reg_mb `
  --out data/processed/preview_reg_mb.pt `
  --perspectives both --regulation reg_mb

python scripts/train_preview.py --format doubles `
  --dataset data/processed/preview_reg_mb.pt `
  --out models/experiments/preview_reg_mb_v1.pt `
  --seed 20260825

python scripts/evaluate_preview.py `
  --dataset data/processed/preview_reg_mb.pt `
  --model models/preview_model.pt `
  --model models/experiments/preview_reg_mb_v1.pt `
  --out data/measurements/reg_mb_v1/reports/preview_mb_v1_comparison.json
```

V1 result on the fixed 933-perspective MB validation partition: legacy
checkpoint 13.50% lead / 11.90% brought / 3.54% joint exact under its legacy
decoder; MB V1 19.08% / 17.36% / 8.47% under constrained decoding. The MB
checkpoint remains an experiment until the simulator preview canary passes.

## Showdown preview mechanics (not OTS rules)

During preview, Showdown places the **first two blocks in your paste** as temporary on-field placeholders (`active: true` in the request). poke-env’s doubles preview then picks legal **switch** combos into the other four roster slots. Those placeholders are **not** locked brings — they are swapped out as part of the 2-step masked combo flow.

**Training implication:** without shuffling paste order, the two mons in paste slots 1–2 are **never brought** (always swapped away). Enable `SHUFFLE_TEAM_ORDER` in `config/settings.py` so all six mons rotate through bringable positions across battles.

## Training (`LEARN_TEAM_PREVIEW=True`)

- `ChampionsVGCRLEnv(choose_on_teampreview=True)` — preview uses the same masked combo action space as battle turns (typically **K=12** then **K=2** on step 0 for a 6-mon paste).
- `TeampreviewActionWrapper` is **disabled** so MaskablePPO chooses preview actions.
- Observations add 2 features: preview flag + selection progress (`src/env/observation.py`).
- Agent and opponent both sample uniformly over legal preview combos (`SingleAgentWrapper._random_preview_combo` for the external opponent; policy combo index for the agent).

## Opponents

- `VGCRandomPlayer` / `MaxDamagePlayer` expose `random_teampreview_command()` for Player-API paths; **training** uses combo indices via `SingleAgentWrapper`, not `/team` digit strings.
- Opponent pool teams are shuffled per battle when `SHUFFLE_TEAM_ORDER=True`.

## Fallback

Set `LEARN_TEAM_PREVIEW=False` to restore fixed preview combo `0` and `DEFAULT_TEAM_PREVIEW` (`/team 3456`).

## Debug

```bash
python scripts/smoke_teampreview.py
```

Logs legal preview combos and writes `logs/teampreview_smoke.json`.

## Checkpoints

Changing observation size **invalidates** old MaskablePPO weights — restart Stage 1 after enabling learned preview.
