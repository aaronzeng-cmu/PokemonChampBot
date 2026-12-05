# Offline corpus contract v1

This is a project data contract, not a recovered mikumiku implementation.
`config/selfplay/p1.json` owns the source recipe, grouping seed, limits and
selection protocol. Runtime rules always come from `config/regulation.py`.
Historical paths and original rules in provenance retain their historical names.

## Build and consumption

`scripts/build_selfplay_corpus.py` creates a new directory under workspace
`tmp`, verifies every file in the P0 engine tree, captures or checks exact public
paste bytes, validates normalized teams with that engine, groups families,
writes four independent manifests and reads each back through the strict reader.
It never changes legacy corpus files, the simulator checkout or live defaults.
Fetching missing originals requires the explicit `--fetch-missing-originals`
flag; otherwise missing originals cause exclusion, and corrupt cached originals
fail the build. Fetching is bounded to declared public Pokepaste IDs and recipe
request/worker/time/byte limits.

Consume through `src.doubles.selfplay.corpus.load_corpus_manifest`, supplying
the expected literal file SHA-256, engine-tree SHA-256 and required split.
Development/final access additionally requires `allow_sealed=True`. This is an
explicit consumer boundary, not filesystem access control. The reader verifies
semantic hashes, unit labels, original bytes and split invariants. Keep the
run's `originals/` beside its corpus files. Paths are absolute and part of file
identity; moving a run requires a newly hashed manifest, not editing evidence
while retaining its old hash.

## Identity, units and source evidence

Each team contains its normalized paste, runtime packed team, six semantic sets,
family/split and all surviving source records. Semantic sets include canonical
species/item/ability/nature/moves, gender, level, IVs, explicitly labeled
`champions_points`, point allocations and Tera field. Move order is preserved
separately; team/set identity sorts members/moves for deduplication. Those
identities describe set composition, not tactical equivalence of lead order or
move slots. Future runtime permutations still require action remapping.

Every admitted set has an explicit nature and point line. Omitted point tokens
on an explicit line mean zero; absence of the entire line is unknown. Negative,
fractional, duplicate, out-of-range and over-budget allocations fail. Conventional
EV inputs require a separately declared conversion arm; they are never treated
as Champions points. Engine changes to species, ability, item, moves, nature or
allocations fail instead of silently becoming a converted team. HP and all five
other stats are independently calculated and compared to Battle state.

`spread_provenance` uses `known`, `imputed` or `unknown`; this recipe admits only
known source-reported allocations and performs no imputation. Known means an
exact species/spread/nature match in the retrieved original or archived structured
source. It does not establish actual tournament stats or rule out upstream
imputation. Missing originals are never replaced with a normalized local file
and mislabeled as the original. Retrieved public bytes, historical normalized
input hashes, original rules/dates, archived records, source differences and
conversions all remain available.

Source identity uses exact Dex identity, explicit archived species conversions,
or the engine's held-item Mega transition. A recipe alias explicitly maps
`Sinistcha [Unremarkable Form]` to `Sinistcha`; its use is recorded per set.
Regional forms with a misleading base slug require their complete name and
archived conversion. The importer does not guess from the slug. Source-reported
Mega forms can identify a base set only when the held item actually defines
that transition. These rules identify spread evidence; they do not silently
rewrite illegal runtime sets.

## Family sealing and selection

Union-find groups equal species rosters, equal source URLs, equal inherited
family IDs, or five shared species/item/ability/move cores, transitively. Thus
spread variants and many one-member replacements remain together. Components
receive a hash of their sorted semantic team IDs. All parent manifests participate;
the most restrictive inherited assignment wins: holdout/final, then
validation/development, then train. Only families with no inherited restriction
are assigned by the seeded target deficit. Duplicate team/source/roster/core/
parent-family keys cannot cross splits. The smoke corpus is eight distinct
training families, not a fifth independent evaluation split.

The recipe's approximate 80/10/10 target is subordinate to preserving historical
seals. Report achieved fractions and archetype/source coverage. Existing BC/PPO
training exposure is not established by these new seals. Final families are
reserved for the new candidate pipeline; they are not certified unseen by every
historical baseline.

Select candidate teams from training families. Use development self-play and
predeclared equal inference/seed blocks for model and team selection. Freeze
selected training-family teams before opening final outcomes. Report fixed
selected-team and unseen-final-family results as separate evaluation arms.
Structural validation of a sealed file does not authorize using its outcomes
for training or selection. This protocol grants no live-play authority.

## Mechanics requirements

`mechanics.json` contains corpus roots, recursive literal/data dependencies,
Mega forms and their abilities, dependency edges, hashed opaque callbacks,
fully validated off-corpus complete-team witnesses and required interactions.
`corpus_transitive` describes the static extraction; `corpus_and_witness_transitive`
also includes witness roots/dependencies. Dynamic callbacks, copied/random moves
and indirect references prevent this extraction from proving complete closure.
The conservative current-Dex envelope is therefore retained as a broader bound;
it deliberately includes illegal/nonstandard entries. Only full-team validator
witnesses certify legality. Missing witnesses and opaque references stay visible.

The current supported reference is the P0-pinned Showdown engine under the
selected rules. P2 observation/decision correctness is pending. No fast backend
exists and no mechanics are certified for one. P3 must turn this requirements
inventory into explicit support/exclusion decisions and differential coverage;
static extraction alone cannot pass the simulator gate.
