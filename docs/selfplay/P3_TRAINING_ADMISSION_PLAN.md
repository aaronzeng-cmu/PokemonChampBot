# P3 training-team admission: concrete next work

2026-10-11. Read alongside `P3_REVIEW.md`. This is an implementation handoff based on the current train corpus and pinned engine, not an admission certificate. No training, corpus editing or Rust-domain expansion occurred during the review.

## Decision

Real training teams can be supported by continuing P3's mechanics implementation. **None can safely enter the current Rust slice by changing configuration alone.** The current reference backend already accepts their full sets; eight additional full reference games with four candidate teams completed in this review. That is useful fixture-generation evidence, not native parity or broad observation certification.

The next deliverable should be **P3b: the first unchanged real training teams admitted through a versioned native capability gate**, followed by more families. Keep P3a's synthetic matchup as a regression and speed baseline. Full P3 remains incomplete until the desired corpus coverage and throughput gates pass.

## What actually blocks admission

The sealed corpus contains 1,250 training teams / 969 families. Every team has each of these blockers:

- Species outside the six-set slice.
- A move list outside the exact Night Shade/Protect domain.
- Held items.
- Allocation/nature/gender outside the fixed set assumptions.

In addition, **1,247 of 1,250 teams carry at least one Mega item**. The three non-Mega teams still need 20–22 distinct moves, active abilities, held items and complex interactions. Their rosters include combinations such as Orthworm/Shed Tail/Lightning Rod, Torkoal/weather/Last Resort, or Aegislash/form changes. Filtering for no Mega does not reveal a ready-made simple cohort.

This is structural. `tools/selfplay_fast/lib.rs` currently stores fixed HP/speed, two PP counters and Protect state; its damage is always 50. `fast_env.py` requires exact fixed sets and exports tensors with two named moves. `selfplay_fast_oracle.js` builds the same restricted projection. Generalized species validation alone would leave moves, stats, items, abilities and observations incorrect.

## First candidate cohort

The read-only inventory in `tmp/p3-independent-review/admission.json` records requirements for every training team. A shortlist sorts by the number of **direct selected-effect callback requirements**, then distinct effects. It includes Mega-form abilities. This is a screening heuristic, not an implementation-cost estimate or complete dependency closure; callbacks with the same count can differ greatly in difficulty.

Start by reviewing these two seeds, then freeze the choice before gameplay outcome evaluation:

1. `0abc5f03067dbc5df1659e2aa10c0fd582f25aa32bf122a463ce22aecb0d2bd6`: Hisuian Arcanine, Garchomp, Gholdengo, Milotic, Raichu, Rillaboom. Six base species, **19 distinct moves, six items, eight selected/base-or-Mega abilities and two Mega forms**. The direct inventory contains 25 callback requirements; this does not count all interactions or core battle rules.
2. `6cf07545295d708b6b223386abd662ab24cc3b489f925a1d1c458aae3462a0c8`: Garchomp, Gholdengo, Incineroar, Primarina, Raichu, Rillaboom. Together with seed 1: **eight base species, 27 moves, seven items, ten abilities and two Mega forms**, spanning two families.

The shared Mega forms are Garchomp-Mega-Z and Raichu-Mega-Y. Seed 1's items are Focus Sash, Garchompite Z, Leftovers, Life Orb, Miracle Seed and Raichunite Y. Its abilities include Competitive, Good as Gold, Grassy Surge, Levitate, No Guard, Rock Head, Sand Veil and Static. This already requires substantive P3 work; it is not a one-file admission change.

Seed 1's move inventory is Draco Meteor, Extreme Speed, Fake Out, Flamethrower, Flare Blitz, Focus Blast, Grassy Glide, Head Smash, Ice Beam, Low Kick, Make It Rain, Nasty Plot, Power Gem, Protect, Recover, Scald, Shadow Ball, Wood Hammer and Zap Cannon. Seed 2 additionally introduces, among other requirements, a real Parting Shot pivot and its interaction with Good as Gold.

After those seeds, the first four shortlisted teams cover three families and require nine base species, 32 moves, nine items, 11 abilities and three Mega forms. The additional IDs are:

- `6b3ea8f99abdd55da630c954997b781940068b716774b5772a421f127d44b092`
- `f94087beec1834d410cbbd02c2130a3b8d2ff37b2f01f925350eb572d441d63d`

All four unchanged teams completed the bounded eight-game reference probe in both orientations and CTS/OTS. None is now certified for Rust. Do not treat membership in the shortlist as an admission flag.

An alternative yield target is the largest training family: 17 semantic teams, seven base species, 34 moves, nine items, nine abilities and two Mega forms. Its full IDs and requirements are in the same inventory. This could unlock more team variants, but represents only **one family** and includes conditional moves, sleep, multi-hit moves and forced switching. Evaluate engineering effort rather than chasing raw team count.

## Work packages, in implementation order

### 0. Repair and freeze the oracle

Fix the remaining Illusion evidence-attribution defect in `P3_REVIEW.md`. Add current-appearance item and move reconciliation tests, including the real disguised teammate entering afterward. Produce a new P2 release without rewriting run 04. Keep the old P3 campaign tied to its original oracle; new P3 evidence must bind the new one.

### 1. Generalize data, state, admission and actor projection

- Load stable numeric species/form/move/item/ability IDs from the pinned Dex. Preserve arbitrary legal Champions points, IVs, nature, gender, level and all four move slots.
- Preserve source move order through a validated corpus-to-runtime adapter. Corpus sets contain provenance fields that `FastBatchPool` currently rejects; project only runtime fields after validating the corpus hash/schema, rather than feeding raw metadata into reset.
- Replace the two-move state/DTO assumptions with typed current stats, stages, types, item state, ability state, four PP counters, statuses, volatiles and relevant durations. Include all future-relevant state needed by the chosen mechanics.
- Version the generalized actor DTO and its independent P2 adapter. Static preview/sheet arrays and hardcoded Hardy/male IDs in the current compact adapter must not survive expanded admission. Maintain private information boundaries and complete legal joint choices.
- Add a capability manifest binding engine build, format, supported effect implementations, dependency/interactions evidence and approved team IDs. Compute missing requirements per team and per proposed opponent pool. Unsupported mechanics must reject before reset or transactionally exit; no silent fallbacks.

### 2. Targeting and general damage/stat rules

Follow the existing P3 ordering: priority/ties, targeting/spread/redirection, then damage/stat modifiers. Implement four-slot move targets, accuracy and immunity, critical hits, damage rolls, STAB/type effectiveness, spread modifiers, stage changes, weight-based Low Kick, recoil, healing and secondary effects. Include ability/terrain hooks in the design; a formula-only damage calculator cannot certify these teams.

Add named chance or enumeration/distribution gates for each newly stochastic rule. The existing Protect/two-way-tie test does not certify accuracy, critical hits, damage rolls, secondary effects or multiway action ordering.

### 3. Lifecycle, field effects, items and abilities

Implement the selected teams' status/volatile lifecycle, entry/end-turn rules, Grassy Terrain and its interactions, then the required items and abilities. Include meaningful combined witnesses: Grassy Glide priority, Grassy Terrain recovery/damage modifiers, Fake Out first-turn/flinch rules, Rock Head recoil suppression, Focus Sash consumption, Life Orb recoil, Leftovers healing, Competitive/Intimidate, Good as Gold, and No Guard.

Review the full pinned source and transitive dependencies for these effects. Literal callback counts and metadata flags are a worklist, not a support proof. Reuse unaffected P3a witnesses at every build.

### 4. Mega, pivots and remaining conditional mechanics

Implement the selected Mega forms' stats/types/ability changes, legal once-per-side activation, move targeting and action ordering through transformation, and public form/ability observations. Match the pinned Champions rules rather than importing assumptions from another format.

Then complete candidate-specific pivots/conditional rules, PP/Struggle and every reachable dependency. A blanket Struggle exit may remain useful for diagnostic kernels, but should not silently censor an admitted training distribution. Either support it or document and measure an explicit limited-domain exclusion. Do not remove moves/items or forbid legal Mega choices to manufacture team coverage.

### 5. Admission evidence and measured expansion

For each proposed cohort:

1. Validate the exact original sets and stats against the pinned reference; preserve semantic IDs, base/family IDs, source assumptions and split seals.
2. Exercise mirrors and cross-team pairs, both sides and CTS/OTS, roster permutations and ordered bring-four choices. Add curated interactions that uniform play rarely reaches.
3. Compare structured actor observations and canonical future state, including event history, pending queues, PP, status/item/ability/form counters, masks, rewards and errors. Minimize mismatches into fixtures.
4. Reach the plan's minimum **100k checked boundaries / 1k full differential games** for the expanded admitted cohort, with no known discrepancy or unexplained domain exit. Track coverage of each mechanic separately; counts alone are insufficient.
5. Rerun applicable stochastic distribution checks and matched complete-game benchmarks. Report real-team throughput separately from the old fixed-damage slice, including encoding, inference, cloning and reset costs.
6. Emit an immutable admission manifest and coverage delta. Report teams, bases and families admitted, plus exact remaining blockers. Keep non-admitted teams available through an explicitly identified reference route for diagnostics; do not count that route toward native throughput.

## Constraints and evidence

Use `CURRENT_REGULATION` through the existing regulation module. Do not refit imputation donors, reassign seals, alter source sets or inspect holdout outcomes to select this cohort. Preserve family/base/variant sampling and event caps as admission grows. These are implementation cohorts, not sufficient diverse training populations.

Review artifacts:

- `tmp/review_p3_admission.js`: read-only per-team requirement inventory.
- `tmp/p3-independent-review/admission.json`: all 1,250 team rows, shortlist, no-Mega teams and largest families.
- `tmp/review_p3_cohort_reference.js` and `tmp/p3-independent-review/cohort-reference.json`: eight bounded reference games, exact team IDs/seeds/actions and outcomes.

No admission flags were changed. First resolve the oracle finding and implement the selected native mechanics; only passing expanded evidence should change that status.
