# P1 corpus and rules checkpoint — 2026-10-10

P1 acceptance passed for the audited, bounded offline corpus slice. P2 has not
started. The user requested review and a check-in after each milestone; check
back here before implementing P2. Engineering, internal-strength and external-
performance reproduction remain unachieved. No playing-strength claim follows
from this corpus or the existing search foundation.

## Implemented and reviewed

- `config/selfplay/p1.json`: source recipe, explicit project aliases, family
  policy, seed/limits and frozen team-selection protocol.
- `src/doubles/selfplay/corpus.py`: source audit, bounded original capture,
  exact-byte receipts, engine verification, semantic deduplication, transitive
  family sealing and strict hash-checked corpus consumption.
- `scripts/selfplay_corpus_validator.js`: current-rule legality, explicit
  spread/nature checks, independent stats, source evidence and mechanics inventory.
- `scripts/build_selfplay_corpus.py`: executable corpus build and exact run envelope.
- `tests/selfplay/test_corpus.py` and `test_corpus_validator.py`: failure boundaries,
  source forms, real engine stats/legality, semantic identity and split integrity.
- `docs/selfplay/CORPUS_V1.md`: consumer, evidence and coverage contracts.

Manual review corrected Mega-item map handling, regional-form source matching,
explicit default-form aliases, lossy raw spread parsing and parent-family leakage
checks. The two legacy corpus versions reassign many held-out families into
training, so their most restrictive assignments are preserved. Earlier build
directories 01–03 remain diagnostic history; 04 is the final measured build.

All 2,686 pre-existing source files covered by P0, excluding this new self-play
slice, retain their P0 hashes. Existing corpus/scheduler/helper/live code and
uncommitted work were preserved. No package installation, simulator upgrade,
commit, training, ladder connection, deployment or emulator input occurred.

## Data and split evidence

Final run: `tmp/selfplay-p1-build-04/`. Its engine verification checked all 1,741
P0 files against tree SHA-256
`1265659082693c95fcdf683a893ea3b763755ff145d8ce131863ff5f474e40fd`.
Resolved rules were MC / `gen9championsvgc2026regmc`, read from the regulation
switch. Historical input paths retain older labels; they do not choose runtime rules.

Two legacy manifests each contain 622 overlapping teams, and the opponent
manifest adds 50 public sources. The structured source has 638 records: 622
mapped records, six recorded duplicate sources and ten previous exclusions.
The complete source audit preserves those exclusions and their original reasons.

All 672 distinct public original pastes were captured with four bounded workers
between 2026-10-10 21:50:06 and 21:50:53 UTC. Exact bytes, SHA-256, URLs and retrieval
times accompany the final build. These are current source captures, not proof
that the bytes were identical when the historical MetaVGC snapshot was retrieved
on 2026-08-30. VGCPastes' original capture date is unknown. Its CSV header labels
the repository Champions M-A; filenames do not override that source evidence.

Of 672 candidates, 667 passed and 104 duplicated another admitted semantic
team, leaving **563 unique teams in 271 families**: 517 MetaVGC and 46 VGCPastes
teams. Five candidates remain excluded because the validator would rewrite their
species or ability: four VGCPastes Mega-form teams and one archived Charizard
Mega team. Exact reasons are in `rejections.json`; no automatic correction was
applied to admit them.

Achieved splits are 132 training teams / 71 families, 123 development teams /
81 families, and 308 final teams / 119 families. Smoke has eight training teams
from eight families. Family proportions are **26.2% / 29.9% / 43.9%**, far from
the proposed 80/10/10. Preserving inherited seals and transitive near-duplicates
resolved 167 components with conflicting parent splits; the largest component
has 71 teams. No seal was relaxed to enlarge training. Stratification was not
imposed over inherited labels. Coverage is reported, not assumed balanced.

The 3,378 member spreads in unique teams are labeled known source-reported
Champions points: 2,959 match retrieved originals and 419 use exact archived
structured evidence. None were imputed by this implementation. Actual tournament
spreads and possible upstream imputation remain unverified. Two sets use the
explicit Sinistcha default-form alias. All admitted sets' six stats match the
independent calculation and every complete team passes the target validator.

Training/development/final tag counts respectively include Tailwind 75/77/179,
Trick Room 59/64/96, redirection 46/44/108, Perish 6/12/5, sun 31/58/163,
rain 15/20/41, snow 10/4/13 and sand 13/8/24. Tags overlap and are rule-based
descriptors, not an expert classification. Full source/tag counts are in
`report.json`. This corpus is concentrated in one Worlds event plus 50 older
sources, and 132 training teams are substantially short of the disclosed roughly
1,260-team training diversity. Do not pad with variants or call diversity matched.

## Mechanics and baseline limits

Static corpus dependency extraction contains 107 species/forms, 243 moves,
136 abilities, 88 items and 36 conditions. Adding validated off-corpus witnesses
gives 109 species, 245 moves, 138 abilities, 88 items and 37 conditions. Fifteen
of sixteen adversarial move requests have validated complete-team witnesses,
including off-corpus Ditto/Transform, Indeedee-F/Follow Me and Sleep Talk.
No legal Metronome witness was found among the attempted rosters/candidates;
this is not a proof of global illegality.

The inventory explicitly records 660 opaque callback/reference entries requiring
semantic review. Its broader Dex envelope contains illegal/nonstandard entries
and does not certify them as legal. The reference is pinned Showdown; P2's
knowledge/action boundary is pending. No fast mechanics support is certified.
The fourteen required interaction groups include pivots, waits, Perish/trapping,
replacements, PP/locks, residual outcomes and copied/off-corpus effects.

The unique frozen team bound to P0's eight-game BC/PPO schedule passes current
rules and independent stats. Policy adapters and execution of that schedule
remain P2 work. Baseline exposure to these historical source teams is unknown;
the new candidate's seals do not establish baseline non-exposure.

## Measured validation and exact artifacts

The final real-engine validation processed 672 candidates in **962.13 ms**,
approximately **698.45 candidates/second**. This includes parsing, strict source
preflight, team legality, stat comparisons and Battle creation for admitted
teams. It excludes source retrieval, mechanics inventory, full games, model
inference, observation encoding and learning. The cached build's measured
16.41 seconds includes engine hashing, input loading/copying, validation,
inventory, splitting and manifest readback; final Git inventory/envelope writing
occurs afterward. These are corpus preparation measurements, not self-play
training throughput. Strength remains **not measured**. P0's 99.47 scripted
games/second remains a separate autoChoose diagnostic, not a P1 result.

Tests: **46 self-play tests passed in 9.96 s** plus **83 adjacent corpus,
scheduler, search, joint-action and state-fork regressions in 4.20 s**, with
zero failures/errors/skips. The sets are disjoint: **129 tests total**. The 46
include 13 P0 tests and 33 P1 tests. Real Node/Showdown ran; none of those checks
were substituted with skip-only evidence. JUnit copies and hashes are in the run.

- Run envelope: `348daf1b28c6f65d33801c625a6273cf60c44bd8e3489585962b59d877740b90`.
- Resolved config: `96be16bf448e332bfa732de65396e4ba42cd8dab0765396775f3c4d8013d4ac2`.
- Measured source tree: `3e79a2ab240cd288aaa3452308da4c96977ed1ba78a5db961242157d20d73023`.
- Train manifest: `56bdd9205ac20b9bfceb63b4204c14bfcdbf423a3f97c0880aa2245f75a12e8a`.
- Development manifest: `0ca7ca167d2c0013c16e6dc3e21a8fe1d0328b6b22000d6dece8c415a3d11535`.
- Final manifest: `9913f5d3c4ea4a0189b2f21ea327ccf32e4887463a6b4afc56f67fbd7613a980`.
- Smoke manifest: `764668e115fb3dbb7e816a71862031a0bcec6e3d3b0131f42494800e57c44b7d`.

All fourteen initial top-level artifact hashes and the envelope were checked
after completion; `postbuild-integrity.json` records that check and preservation
of existing source. That post-build receipt and this report were written after
the measured envelope and are not inputs to its source-tree digest. Raw originals
are individually hashed in receipts, not merely covered by a directory name.

## Commands and continuation

Run from `C:\Projects\Fun\PokemonChampBot` using the dedicated Python environment:

```powershell
& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -m pytest tests/selfplay -q -p no:cacheprovider --basetemp tmp/selfplay-p1-tests-final2 --junitxml=tmp/selfplay-p1-tests-final.xml

& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe -m pytest tests/test_team_corpus.py tests/test_team_scheduler.py tests/test_simultaneous_search.py tests/test_joint_action_scorer.py tests/test_joint_slot_mask.py tests/test_state_fork_collector.py -q -p no:cacheprovider --basetemp tmp/selfplay-p1-adjacent --junitxml=tmp/selfplay-p1-adjacent.xml

& C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/build_selfplay_corpus.py --out tmp/selfplay-p1-build-04 --test-report tmp/selfplay-p1-tests-final.xml --test-report tmp/selfplay-p1-adjacent.xml
```

Those are the executed final commands. For a new run choose fresh `--basetemp`
and `--out` directories; completed evidence is not overwritten. The builder
defaults to the frozen P0 engine/schedule and existing original cache. To
capture missing sources explicitly, add `--fetch-missing-originals`; keep the
resulting bytes/receipts because public URLs can change. Offline poke-env tests
used the documented outside-sandbox socket route, and the build used read access
to the adjacent pinned simulator. Neither opens a public battle connection.

Continue at P2 after the user's requested check-in: implement the structured
reference/knowledge/action contracts against the eight-team smoke corpus;
record every decision phase, leakage perturbation, action round trip and snapshot
boundary. Do not start model training or reinterpret P0 autoChoose as a policy.
