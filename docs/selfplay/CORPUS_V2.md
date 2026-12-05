# P1b corpus and seal contract v2

This is a project contract, not a recovered author implementation. Runtime format
selection comes exclusively from `config/regulation.py`. V1 corpora and their
exact bytes remain readable and unchanged.

## Consumption

`load_corpus_manifest` requires the exact corpus file hash and verified engine
tree hash. Development/final access additionally requires `allow_sealed=True`.
Training and smoke readers do not receive that authorization implicitly. V2
requires a local, hash-bound seal registry; an imputed member additionally
requires the local frozen donor pool and matching imputation configuration hash.
Original public bytes must remain beside the corpus and match their receipts.

Team/set semantic IDs include the normalized allocation, nature and composition.
`base_team_id` excludes allocation and nature. Family matching conservatively
connects identical species rosters, five identical composition cores, shared
source URLs, legacy parent families and explicit published event/player lineage.
It runs before donor fitting. Spread variants remain in their family's split.
Source copies retain their distinct evidence and contribute one semantic team.

## Persistent seals

The registry records immutable assignments and generation inputs. Stable keys
survive family-ID changes; `family_aliases` retain historical family identities.
Builders verify explicit prior run envelopes and registry bytes. Old nominal
train, development and final labels cannot be silently redistributed to recover
an 80/10/10 ratio. A new component bridging restrictions is quarantined.

`training_exposures` is separate from nominal assignment. It is empty for this
milestone because no policy training occurred. Historical baseline exposure is
unknown. Exposure intersecting a development/final restriction fails validation.

Provisional diagnostic builds are retained too. If branch histories disagree,
their assignment records remain verbatim, and the complete conflicting component
is excluded from **every** active arm. `quarantined_histories` binds those keys,
reasons and input run/registry hashes. Neither the reader nor builder can reuse
such a lineage by picking a preferred branch. This retirement does not establish
that previously trained evaluation data are clean.

## Observed and assumed fields

Six explicit species/forms, held items, abilities and moves are required. Mega
normalization uses the selected engine's item transition. An observed valid
pre-Mega ability is preserved. A Mega ability is converted only with one
unambiguous published/engine pre-Mega ability; ambiguity is rejected. Explicit
regional/gender/form spellings are normalized with conversion records.

Observed nature is preserved. A whole absent allocation line stays unknown.
Coordinates omitted from an ordinary explicit `EVs:` line mean zero; an explicit
zero is observed evidence. Explicit `partial_coordinates` constraints are
supported by the inference API and cannot be overridden. No acquired source in
this build declares partial-coordinate semantics. Conventional EVs are rejected,
never divided or clipped into Champions points. Explicit incompatible IVs also
fail current-format validation.

The first donor generation is frozen from original P1 training teams only. A
donor must match species, ability, relevant Mega item, offensive/support role,
speed-control role, known nature, fixed coordinates and at least two moves.
Maximum overlap wins, with seeded semantic-ID tie-breaking. Missing values fall
back to versioned fast-attacker, slow-attacker or bulky-support templates. The
selected engine supplies the total budget; this version supports its Champions
32-point per-coordinate contract and fails other mod contracts explicitly.

Every imputed member records original observations, assumed nature/points,
method/version/seed, donor semantic ID or template ID, donor-pool hash and full
inference-configuration hash. The independently calculated final stats must
match the reference simulator. Generated allocations never become their own
source evidence. `known` means source-reported, including explicitly identified
unverified aggregator records; actual tournament spreads remain unverified.

## Sampling and limits

Sampling chooses a family uniformly, then a base composition, then a variant.
The event cap applies to **all** published event identifiers attached to a team.
Collection fallback applies only when no event is published. Constraints can
make a batch infeasible, which raises an error instead of relaxing the cap.
The frozen recipe uses one materialized allocation per incomplete candidate;
distinct published spread variants are reported separately from base teams.

Public acquisition caches exact bytes with TLS verification, hashes and retrieval
receipts, at most four workers, bounded attempts/time/size and explicit request
caps per invocation. A cache-only invocation performs no requests. Request totals
across this milestone's invocations are disclosed in `P1B_REPORT.md`; starting a
new fetch invocation must not be interpreted as permission to expand its budget.
Discovery is deliberately capped; advertised catalog totals are not acquired
records. Twenty-three unclassified page-wide links remain quarantined.

Legality, independent stats and mechanics dependency inventories do not establish
full-match correctness or playing strength. P2 still must implement the actual
decision/information contract before bounded gameplay smoke tests or training.
