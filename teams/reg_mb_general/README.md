# Regulation MB general team corpus

This is the role-neutral team corpus for teaching one policy to pilot multiple
Regulation MC teams. The Worlds 2026 capture originated under M-B; those teams
remain legal in M-C and are now loaded as the M-C training pool.

## Layout

- `incoming/`: unreviewed Showdown exports. Files here are ignored by loaders.
- `train/`: teams that may be assigned independently to the learner or opponent.
- `validation/`: unseen team families used for iteration and model selection.
- `holdout/`: sealed unseen families used only at milestone boundaries.
- `manifest.json`: the authoritative membership, lineage, and split contract.

## Current MetaVGC import

The current corpus was captured from the MetaVGC Worlds 2026
featured collection (then Regulation MB). It contains 622 unique, Showdown-verified exports grouped
into 252 six-species roster families: 415 train, 103 validation, and 104
holdout. MetaVGC advertised 644 entries; 638 unique records were resolved, six
exact exports were deduplicated, and ten incomplete, ambiguous, or illegal
records were rejected. The capture and every exclusion remain auditable under
`sources/`; the two simulator-invalid exports are retained under
`incoming/metavgc_worlds_2026_rejected/` and are ignored by corpus loaders.

Rebuild from an existing captured source and resumable Pokepaste cache with:

```powershell
conda run --no-capture-output -n PokemonChampBot `
  python scripts/import_metavgc_featured_teams.py `
  --source-json tmp/metavgc_worlds_2026_all_teams.json `
  --capture-report tmp/metavgc_worlds_2026_capture_report.json `
  --replace-source-import
```

An exact source count can optionally be enforced with
`--expected-source-count`; the default accepts a nonempty capture and records
its actual cardinality instead.

Do not copy near-duplicate variants of an archetype across splits. Give those
teams the same `family_id`; the validator also rejects an identical six-species
roster appearing in more than one split even if its family was mislabeled.

## Adding a team

1. Put an unmodified six-Pokémon Showdown export in `incoming/` and establish
   that it is legal in `gen9championsvgc2026regmc`.
2. Assign its whole team family to one split and move the file into that split.
3. Add an entry to `manifest.json` using this shape:

```json
{
  "team_id": "rain_balance_001",
  "family_id": "rain_balance_archaludon",
  "split": "train",
  "file": "train/rain_balance_001.txt",
  "sha256": "<sha256 of the exact file bytes>",
  "mb_legality": "showdown_verified",
  "source": {
    "name": "tournament or builder name",
    "reference": "URL, replay ID, or local provenance note",
    "retrieved_at": "YYYY-MM-DD"
  },
  "tags": ["rain", "balance"]
}
```

Use lowercase stable IDs containing letters, numbers, `_`, or `-`. A source URL
is useful but not required; a durable local provenance note is sufficient.
`mb_legality` may be `pending` while curating in a non-production corpus, but a
training run should require `showdown_verified`.

Validate the scaffold or a populated corpus with:

```powershell
conda run --no-capture-output -n PokemonChampBot `
  python scripts/validate_reg_mb_team_corpus.py
```

Before training, additionally require at least one team and completed Showdown
legality checks:

```powershell
conda run --no-capture-output -n PokemonChampBot `
  python scripts/validate_reg_mb_team_corpus.py `
  --require-nonempty --require-showdown-verified
```

## Intended self-play contract

The next population milestone should draw the learner and opponent teams
independently from `train/`, balance every team between p1 and p2 and between
learner/opponent roles, and record both team IDs on every rollout. Validation
and holdout teams must never update the policy, critic, PFSP payoff table, or
normalization statistics. Promotion should report both matchup-macro results
and team-macro results so one common team cannot dominate the score.
