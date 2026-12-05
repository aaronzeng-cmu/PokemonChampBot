# P0/P1 review and corpus expansion handoff

Reviewed 2026-10-10 (America/New_York). Public-source retrievals occurred on
2026-10-11 UTC. This review preserves the original P0/P1 evidence and implementation.

## Recommendation

Accept P0 as a bounded diagnostic/provenance milestone. Accept P1's current
corpus as reference-environment input, with the two implementation fixes below
required before extending it. Do not treat P1 as satisfying the large-scale
training-diversity objective. P2 can use the existing smoke corpus; expanding
data need not delay the observation/action work, but should precede serious PPO
training and the final P3 mechanics scope freeze.

No playing-strength result was produced by P0/P1. The reports correctly distinguish
Node autoChoose throughput, corpus-validation throughput, and training throughput.
The 128 scripted games and 698 candidates/second are not a training capacity estimate.

## Findings, ordered by impact

### 1. High: newly assigned holdouts are not persistent across corpus expansion

Location: `src/doubles/selfplay/corpus.py:154–167`, together with the source
discovery at lines 44–55 and the build call in `scripts/build_selfplay_corpus.py`.

`group_and_split` inherits only `sources[].parent_split` from the old legacy
manifests. It ignores a team's existing P1 `split`. Uninherited components are
assigned again using global target deficits and a hash ordering. There is no
previous-P1-manifest input to the builder. Family IDs also depend on all member
team IDs, so adding a variant changes that ID.

**Reproduction:** using the existing test fixture, assign 20 distinct new
families with seed 42 and 80/10/10 fractions. Pass those already assigned teams
back to the same function with 80 additional distinct families. Both original
final families move into training; one development family moves into final.
No exception is raised. This is a forward-compatibility failure for the proposed
expansion, not evidence that build-04 currently has cross-split leakage.

**Required change:** consume a hashed append-only seal/exposure registry covering
every previous P1 generation. Resolve restrictions using stable semantic team,
source, roster and core identities, not just the changing component hash. Preserve
prior seals and actual training exposure. A new bridge between a trained component
and a final component cannot be repaired by promoting the trained component into
final: quarantine the bridge or explicitly retire the affected evaluation family.
Do not claim trained data becomes unseen after relabeling it. Test both expansion
and bridge-merger cases. Preserve the existing legacy restrictions too.

### 2. Medium: engine verification misses added runtime files

Location: `src/doubles/selfplay/corpus.py:217–230`.

`verify_engine_manifest` verifies each recorded path and hash but never compares
the current file inventory with the frozen inventory. Adding a file under a
covered runtime scope therefore passes. Dynamically discovered mod/data files or
an optional module that was previously absent can change the loaded engine while
the reported engine-tree hash stays unchanged.

**Reproduction:** construct a synthetic manifest containing `dist/index.js`, add
`dist/new-runtime-module.js`, and verify the manifest. Verification succeeds and
reports one verified file. Existing tests cover changing a recorded file, not
adding one. The real adjacent simulator was not modified for this review.

**Required change:** centralize P0's inventory specification and have consumers
re-enumerate those same scopes and dependency package trees, comparing path sets
as well as bytes. Reject additions, removals and changed bytes. Also make the
source/rebuild comparison symmetric for executable files so stale orphan build
files cannot be called source-consistent merely because all newly built files
match. Add targeted tests; retain the original P0 evidence and create new evidence
after the fix. No actual changed engine or corrupt build-04 artifact was found.

### 3. Training gate remains open: 132 teams / 71 families is a narrow corpus

P1 contains 563 unique legal teams across 271 families, but only 132 teams and
71 families are in training. Development has 123/81 and final has 308/119.
Family proportions are approximately 26/30/44, not 80/10/10. Most source teams
come from one Worlds collection. The report discloses this accurately; calling
it a complete performance-replication data milestone would overstate the result.

The conservative family policy and inherited seals explain the reduction. Do
not relax the family matcher merely to inflate training counts. Instead add
new event/community families and measure how many survive legality, semantic
deduplication and sealing. Spread variants augment robustness but do not count
as new independent team families. The 1,260 disclosed mikumiku teams were a
source-scale reference, not proof of a particular family count or split ratio.

P1's explicit known-spread-only validator is also a deliberate limitation that
now needs extending: the user's latest instruction authorizes assumed spreads.
Adding OTS URLs alone will not admit them; the validator currently rejects them
before any imputation pathway exists.

## Checks performed

- Read both reports, corpus/run contracts, continuation, configs, builders,
  provenance, split logic, reference probe and relevant tests.
- Re-ran `tests/selfplay`: **46 passed in 14.69 seconds**, no skips. Used the
  PokemonChampBot conda interpreter and the documented outside-sandbox local
  test route. Did not re-run the previously reported 83 adjacent tests.
- Independently recomputed both run-manifest envelope hashes and all **8 P0 +
  14 P1 top-level artifact hashes**; they match the reports. This is integrity
  checking, not an independent rerun of every historical measurement.
- Verified all **1,741 recorded files** against the actual adjacent simulator;
  no extra files currently exist in its sim/data/lib/config/dist scopes.
- Reproduced both implementation findings using synthetic fixtures under `tmp`.
  Script: `tmp/selfplay_review_probe.py`; results:
  `tmp/selfplay-review-evidence/review-probes.json`.
- Retrieved six public source pages/exports successfully; LabMaus failed
  certificate validation. Retrieved nine distinct sample pastes and one public
  Limitless team sheet. A duplicate across MetaVGC collections reduced the ten
  selected paste slots to nine requests. Exact bytes and receipts are under
  `tmp/selfplay-review-sources/`.

## Verified expansion sources

### VGCPastes: easiest immediate expansion

The [existing public spreadsheet](https://docs.google.com/spreadsheets/d/1axlwmzPA49rYkqXh7zHvAtSP-TKbM0ijGYBPRflLSWw/edit#gid=791705272)
currently contains **1,104 primary team rows/URLs**, versus 50 imported by P1.
**1,054 primary URLs are absent from P1's original-paste receipts.** Its header
explicitly labels this tab Champions M-A; the local filename does not determine
its rules. Of these 1,104 rows, 965 say spreads are present and 139 say they are
absent. The sheet contains 829 replica checkmarks and 275 rows without one.

For offline self-play, replica availability is unnecessary. Remove that source
filter. The older importer selected the newest 50 teams with both spreads and
replicas, leaving a substantial existing public resource unused. Two sampled
"No" entries have six members and six nature lines but no point allocations;
they are direct candidates for the new imputation arm. Check actual raw fields,
not only the spreadsheet flag. Validate every older-format team under current
rules and preserve its original rules metadata.

### MetaVGC: prioritize current rules and multiple events

The [current-regulation collection](https://metavgc.com/teams/featured/regulation-mc)
advertises 13,215 teams. The [Louisville collection](https://metavgc.com/teams/featured/regional-louisville)
advertises 1,027. Those are website counts, not counts of unique, legal or new
training families. Both initial HTML responses contain 24 structured team records
and paste URLs; the union is **45 distinct URLs**, all absent from P1's receipts.
Pagination and full collection yield are not yet verified.

The initial records include tournament IDs/dates, original rules, species, moves,
items, abilities, natures and point allocations. Capture exact records and follow
their public paste links. Record upstream provenance separately: aggregator
allocations are source-reported values, not necessarily the player's actual
tournament spread. Sample exports contain Mega headers and bracketed regional
forms, so the explicit, audited base-form normalization pathway is needed.

### Limitless: a primary public OTS source

[Completed VGC tournaments](https://play.limitlesstcg.com/tournaments/completed?game=VGC)
provide event and player pages. This [verified team sheet](https://play.limitlesstcg.com/tournament/6ac24e1d245696afb351603f/player/playtytar/teamlist)
contains six members, items, abilities, four moves and natures, but no allocations.
It corresponds to a team indexed by MetaVGC, demonstrating why cross-site copies
must share provenance and family identity rather than count as independent data.
Use public OTS from multiple organizers and events; an API key is not needed to
read this verified public example. API bulk access has not been verified.

### Victory Road and LabMaus: secondary discovery leads

[Victory Road's replica archive](https://victoryroad.pro/champions-replica/) and
[Champions Arena II event page](https://victoryroad.pro/vr-champions-arena-2/)
are useful curated leads. However, the 23 paste URLs extracted from the *entire*
replica page are not an accepted Champions dataset: both sampled URLs contained
older Scarlet/Violet teams. They are quarantined in the discovery index until
their exact source sections are established. Parse per event/section, follow
actual public sheets, and require current-rule legality. Attendance is not an
available-paste count. [VR Pastes](https://www.vrpastes.com/) explicitly supports
public OTS with hidden allocations; ingest only public content.

[LabMaus](https://labmaus.net/) is a relevant tournament/teams lead, but web fetches
timed out and the local HTTPS request failed certificate verification. It adds
zero verified teams in this review. Do not disable TLS verification to import it.

## Handoff artifacts and next action

`docs/research/team_diversity_candidates_2026-10-10.json` contains **1,172 distinct
discovered URLs**: 50 already captured by P1, 1,099 new unvalidated candidates,
and 23 additional quarantined page-wide links. Each URL retains its source
collection and available row/event metadata. URL novelty is not semantic novelty.
This file is a discovery index; no new team has been admitted into training.

Implement the bounded follow-up in `docs/selfplay/P1_DIVERSITY_EXPANSION.md`.
Keep the original reports/build-04 snapshots intact, generate a new corpus
version, and report actual added training families before declaring the data
gate complete. P2/model training/live defaults were not changed in this review.
