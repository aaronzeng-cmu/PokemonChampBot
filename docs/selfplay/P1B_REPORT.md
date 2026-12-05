# P1b diversity expansion and reproducibility review

Completed 2026-10-10 local time; some retrieval receipts are dated 2026-10-11 UTC.
The authoritative release is `tmp/selfplay-p1b-build-05/run-manifest.json`.
This completes the requested review fixes and bounded P1b import. P2 gameplay and
playing strength remain unmeasured. No training, paid compute, ladder play, live
deployment or emulator input occurred. The existing matrix-search foundation is
not a performance replication.

## Results and acceptance

- Training: **1,250 unique teams / 1,210 base compositions / 969 families**,
  up from 132 teams / 71 families. There are 992 distinct species rosters.
- Development: 154 teams / 146 bases / 98 families.
- Final: 397 teams / 329 bases / 119 families.
- Total: 1,801 teams / 1,186 families. Smoke: eight training families.
- 1,118 additional training teams from 1,486 captured candidates: 75.24% yield.
  Both the 500-base/200-family pilot and 1,000–1,500-base/300-family scale-candidate
  diversity targets pass. These are data targets, not permission for training.
- **162 targeted tests passed**, zero failures/errors/skips: 79 self-play tests
  in 13.80 s and 83 adjacent helper/search tests in 6.68 s. The adjacent run
  emitted only a denied pytest-cache-write warning. JUnit files are hash-bound
  inside the release. Independent corpus read-back also passed for every split.
- All 563 original P1 teams passed current-format legality and independent-stat
  revalidation against the clean reference image, preserving their semantic IDs.

The achieved family fractions are 81.70% train / 8.26% development / 10.03% final;
team fractions are 69.41% / 8.55% / 22.04%. Inherited restrictions determine these
ratios. Family matching was not weakened to reach the targets.

## Review fixes and further findings

Engine production and consumption now share the same complete inventory
enumerator. Verification compares file sets as well as contents, including
observed dependency package trees. Added, removed and modified runtime files
fail verification. The rebuild comparison detects orphan executable/data outputs.

That stronger check found **28 pre-existing orphan compiled files** in the
adjacent simulator, involving stale mod/random-battle outputs. Earlier evidence
was not rewritten to hide this finding. The adjacent checkout was not modified.
`tmp/selfplay-p0-verification-06/` contains a source/dependency-exact isolated
image, rebuilt without those orphans: **1,322 inventoried files, zero rebuild
mismatches**. Its entry-point hash still matches the original pin. The original
1,741-file inventory remains unchanged and independently checks out. Its older
one-way rebuild result is superseded by this new verification generation.

Split assignment now consumes hash-bound prior runs and a persistent seal
registry. Stable roster/core/source/lineage keys survive family-ID changes;
aliases retain historical family identities. All original P1 assignments are
preserved. Actual training exposure is recorded separately and is empty here;
historical baseline exposure remains unknown. New mixed-split bridges are
quarantined, rather than silently reassigned.

Two provisional P1b diagnostic branches disagreed on keys touching 50 earlier
teams: 33 nominal train and 17 development assignments. No original P1 assignment
changed, and no training or outcome evaluation occurred. Nevertheless, both
histories are retained verbatim, and conflicting connected lineages are retired
from **all** active arms. This is not a claim that contaminated holdouts can be
repaired by relabeling. Release quarantine contains 52 candidates connected to
those histories and 10 other new bridges: **62 total**. Later diagnostic
generations are inherited too. Consumers reject retired lineage keys.

The mechanics audit also corrected a pre-existing map/string mismatch:
Champions Mega items map base species to Mega forms. The dependency inventory now
visits the mapped forms and their abilities; it no longer emits `objectobject`.
The sampler now caps every published event associated with a copied team,
instead of only the first sorted identifier.

## Source acquisition and yield

Source batch `tmp/selfplay-p1b-sources-03/` freezes **1,419 unique Pokepaste URLs
and 67 public Limitless sheets**, with no unresolved acquisition failures. It
includes all 1,104 VGCPastes Champions-tab URLs, 448 MetaVGC structured rows from
captured initial pages and four bounded 100-row public catalog pages, and public
sheets from six distinct Limitless organizers. Structured rows and URLs overlap;
they are not extra unique teams.

The verified public client uses read-only POST catalog pagination. Exact response
bodies, request bodies, URLs, retrieval times and hashes are retained. Limitless
exports are extracted as literal strings without executing page JavaScript.
Published event/player IDs, UTC event dates and the exact source rules label
(`Regulation Set M-C` in these six captured events) are preserved. This label is
historical source evidence; runtime format selection still comes solely from
`config/regulation.py`. Raw HTML remains the original beside the extracted text.

The six organizers are Team Rocket Spain, Thavorian Skies, VGC Girls and Theys,
Chadweezy95, Outlanders Trainers' Camp and Øutcasts Dominion Intl. The selected
events occurred on October 10, 2026. They broaden organizers and team styles,
but this primary-sheet batch does not establish temporal diversity.

Across this milestone's fetch invocations there were 1,429 uncached team-request
attempts and 26 discovery attempts, including eight public client-JS captures and
two early API responses that exceeded the initial byte cap. These are below the
project caps of 2,000 and 36. Retries count as attempts. Source replay 03 used
**zero public requests**. Acquisition uses verified TLS, at most four workers,
bounded retries/backoff/time/bytes and resumable hash-checked caches. Caps apply
per invocation; the cumulative totals above are disclosed explicitly. No further
fetch invocation is part of this completion.

Discovery is deliberately truncated at the recipe's page/event/sheet limits.
Advertised catalog totals are not acquired counts. The 23 unclassified Victory
Road page-wide links remain quarantined. Earlier source batches 01/02 remain as
diagnostic evidence. The release retains 2,126 source receipts and exact bodies
under its originals directory, including original P1 provenance.

Of 1,486 captured candidates, 1,388 passed composition validation; 62 were
quarantined before inference; **all 1,326 remaining candidates passed full
validation and independent stats**. Merging with original P1 removed 88 semantic
duplicate rows while retaining their evidence. Ninety-four admitted teams have
multiple source URLs. Three base compositions occur in both primary and
aggregator sources, with differing materialized/published spreads; these share
their base/family sampling weight. This batch has no exact semantic primary/
aggregator duplicate after inference; that deduplication path is tested directly.

The 98 composition rejections are: 38 incomplete compositions, 29 ambiguous
pre-Mega abilities, 15 validator ability rewrites without explicit normalization,
six incompatible IV allocations, three unresolved form spellings and seven other
current-rule legality failures. Examples of remaining form spellings are Rotom
bracket labels and Maushold Family of Four. These are rejected, not guessed.
Exact per-candidate reasons are in `rejections.json` and `bridge-quarantine.json`.

Accepted normalization events: 553 held-item Mega-to-base conversions, 456
published pre-Mega ability resolutions, two unique-engine ability resolutions,
151 explicit form spellings and three accented-nature spellings. Counts describe
conversion events, not unique teams.

## Allocation assumptions and sampling

`role-points-v1` uses seed 1701 and a frozen **446-set donor pool from original
P1 training only**. Composition seals are frozen before donor fitting. Neither
new development/final allocations nor their frequencies fit the recipe. Donors
match species, ability, relevant Mega item, role, speed control, known nature,
fixed coordinates and at least two moves. Deterministic templates fill only
missing allocations/natures when no donor matches. Known natures and explicit
zero coordinates are preserved. Conventional EVs are rejected without conversion.

Training has 7,500 member allocations: **6,682 source-reported known (89.09%) and
818 explicitly imputed (10.91%)**. Of the assumptions, 594 use a training donor
and 224 use a role template. There are 149 training teams with at least one
assumption, and 229 member natures are explicitly assumed. Development has 30
imputed members; final has 234. All final stats were independently checked.
“Known” does not certify actual tournament spreads or upstream aggregator
inference; those epistemic limits remain recorded. Public OTS does not claim a
stat allocation when none is published.

One allocation is materialized per incomplete candidate. Other distinct source
spreads remain variants: training's 1,250 semantic teams represent 1,210 bases.
The sampler chooses family, then base, then variant, so variants do not multiply
base weight. Its project-default event cap is 25%; the 64-draw smoke sample's
largest event contribution is 14, below the cap of 16. It errors on infeasible
caps. The contract is in `CORPUS_V2.md`.

All seeds, budgets, split ratios, donor/template heuristics, event caps and
diversity thresholds here are **project defaults**, not disclosed mikumiku37
hyperparameters. Generated fields never serve as their own original evidence.

## Training coverage and mechanics continuation

Training spans 63 published event/source groups, six primary-sheet organizers,
190 species, 135 held items, 365 moves and 73 distinct Mega items. Group counts
are evidence identifiers, not a guarantee that every alias names a distinct
real-world event. Source collection and original rules-period histograms are
included in `report.json`.

Training archetype tags: Fake Out 907, pivot 696, Tailwind 694, setup 500,
redirection 463, Trick Room 459, sun 321, rain 245, terrain 182, sand 120, snow 64
and Perish 50. Snow, sand and Perish/trapping remain relatively sparse. Forty-five
teams combine a Perish tag with a trapping ability or Gengarite; five teams have
an explicit trapping move. These are presence diagnostics, not verified complete
tactical strategies.

The largest connected families contain 89 final teams / 71 bases across seven
rosters, 38 final teams / 29 bases across four rosters, and 36 development teams /
32 bases on one roster. Shared-roster, five-core, source, legacy-family and
event/player grouping reasons are recorded in the review's largest-family
diagnostic. Large components remain conservative; no matcher threshold was relaxed.

The expanded transitive inventory contains 274 species/forms, 372 moves, 189
abilities, 140 items and 51 conditions; these include inferred dependencies.
Relative to P1 it adds 168 species/forms, 129 moves, 53 abilities, 52 items and
15 conditions, and removes the bogus `objectobject` species. The new requirements
include Mega-form abilities, Emergency Exit, Parental Bond, Imposter, Magic
Bounce, partial trapping, Salt Cure, Syrup Bomb, terrain/seed interactions,
Chilly Reception, Destiny Bond and additional switching/damage effects. Counts
reflect both data breadth and the corrected Mega closure.

There are 1,477 dependency edges, **965 opaque callback/reference requirements**
(previously 660), and 15 legal full-team adversarial witnesses. P3 must consume
the full `mechanics.json` and review `mechanics-delta.json` before freezing support.
Literal dependency extraction and witnesses do not certify dynamic/copy/random
effects or a fast engine. No fast-backend mechanics are certified.

## Measured local throughput and strength

Observed-composition validation: 1,486 candidates in 1,192.3118 ms, approximately
1,246.32 candidates/s. Full assumption/legality/independent-stat validation:
1,326 candidates in 53,459.9331 ms, approximately **24.80 candidates/s**. Original
P1 revalidation took 762.1602 ms for 563 teams. Total build time before envelope
serialization was 125.1745 s, including source integrity/copying, seal-history
checks, donor preparation, corpus read-back, sampling and mechanics inventory.

These are local validation measurements using PokemonChampBot Python 3.11 and
the frozen reference image; hardware evidence remains hash-bound to P0's
`hardware.json`. They are not decision, game, search or training throughput.
The assumption path includes repeated frozen-donor verification and is not
comparable to P1's known-only validation timing without accounting for that work.
No strength games were run; no win rate, Elo improvement or replication label
has been established. Bounded gameplay smoke waits for P2's decision contract.

## Exact manifests and commands

The immutable release envelope SHA-256 is
`7b853a4fcb956be2a3bc837986947ff50b5a985078632ed37f5130857b780228`.
Its file SHA-256 is
`923b5a89c1d58a12de0d19f90f31cdb1b32f1cab103caa27ee8eed1612a6d96b`.
The distinction matters: the envelope hashes canonical content without its own
hash field; the file hash covers exact serialized bytes.

- Clean engine tree: `055e819524091385b92da0cf82c8a64906fc51b3febabe042cb9df9804947361`.
- Engine manifest file: `c0813dd36b03fd14993664c5fa0212ea95df897c2b6bc6f94901e3e6f8009cc1`.
- Train corpus: `cd138dbbe33aa82ef126ee980040a38cb587cd40b84a09007f0d354957676dc8`.
- Development corpus: `dfdfb8c71448da26593bc35611b71163abfb1c87428e191c9ba3fb528e28e482`.
- Final corpus: `68d3b734e8ef20115d110c4885f49a3ed21065e1f49ecc37625f25d69a665944`.
- Smoke corpus: `bc125900c12e3ca73774b2eeecf55de183c2a5aa50542ce0b5102ac14526feba`.
- Seal registry canonical: `bf409e45b80f31b1d76675d5637bbf42e824d040a6dc14eb1f1654d5a3575b76`.
- Seal registry file: `5650a624470b4cc1dac59f777a6385f63df500a81992a9ba36382192ea264eb7`.
- Donor pool canonical: `da9db4589acc907f3c5048e57917c86396c0adb97a45ddea089ece3fff66e3f6`.
- Donor pool file: `94b67cad0d4fedd67897d4fcd48fe83cc92aff09d3b80d6be3616c36ea94946b`.
- Source batch manifest: `51db4142a461c85a903c66907993cff0b2380140acd1dd5b00122c46dd1cf947`.
- Recipe: `c0b32a9e7b842c73a37fe88c948ae885f71f9ac3d97de4529a15fac7bef045d1`.
- Mechanics file: `1b636736b300c647f6889157f6561ee8ecb21e4e49c15dad60aab1b16f2497eb`.

Exact executed commands, from `C:\Projects\Fun\PokemonChampBot`:

```powershell
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/verify_selfplay_engine.py --out tmp/selfplay-p0-verification-06
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/acquire_selfplay_diversity.py --config config/selfplay/p1b.json --cache tmp/selfplay-p1b-cache --out tmp/selfplay-p1b-sources-03
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest tests/selfplay -q -p no:cacheprovider --basetemp tmp/selfplay-p1b-final3-test-temp --junitxml tmp/selfplay-p1b-final3-tests.xml
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' -m pytest tests/test_team_corpus.py tests/test_team_scheduler.py tests/test_simultaneous_search.py tests/test_joint_action_scorer.py tests/test_joint_slot_mask.py tests/test_state_fork_collector.py -q --basetemp tmp/selfplay-p1b-adjacent-test-temp --junitxml tmp/selfplay-p1b-adjacent-tests.xml
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' scripts/build_selfplay_diversity.py --config config/selfplay/p1b.json --sources tmp/selfplay-p1b-sources-03 --out tmp/selfplay-p1b-build-05 --test-report tmp/selfplay-p1b-final3-tests.xml --test-report tmp/selfplay-p1b-adjacent-tests.xml
& 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe' tmp/selfplay-p1b-audit.py --run tmp/selfplay-p1b-build-05/run-manifest.json --out tmp/selfplay-p1b-review-01
```

Output directories are immutable; reproduction must use fresh output/basetemp
names. `--fetch` is deliberately absent from the cache replay. The run manifest
contains exact dirty source-tree hashes, all corpus/donor/seal/config bindings,
test hashes and artifact paths. Ignored `tmp` evidence must be retained or copied
together with its bound originals, engine, inputs and prior seal histories.

`tmp/selfplay-p1b-review-01/review-manifest.json` binds the post-build acceptance
audit, mechanics delta, largest-family diagnostic and final documentation.
`CONTINUATION.md` records the P2 next step and the frozen-donor/append-only-history
constraints for future extensions. Earlier P0/P1 reports and generated evidence
remain unchanged; existing helper/live behavior remains untouched.
