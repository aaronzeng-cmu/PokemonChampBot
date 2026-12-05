# P1b: diverse public teams with explicit spread assumptions

Implementation handoff, 2026-10-10. User has authorized assuming stat spreads
where necessary. Read `P0_P1_REVIEW.md` first. This is a project design, not a
claim that the original bot used these exact settings.

## Deliverable and scope

Extend P1 to acquire diverse current-legal teams from public sheets and pastes,
including incomplete stat allocations. Produce a new immutable corpus build and
reviewable report. Preserve P0/P1 build-04 evidence, legacy seals and live defaults.
Use the PokemonChampBot conda environment. Derive every runtime format from
`config/regulation.py`; historical source labels in recipes remain historical.

P2 can continue using its existing smoke corpus. Finish the expanded mechanics
requirements before freezing P3 support and finish this data gate before a large
PPO run. Adding data is not authorization to run ladder games or paid training.

## Work package 1: fix reproducibility boundaries first

1. Re-enumerate the complete P0 engine inventory when verifying it. Compare file
   sets and bytes; cover added/removed/changed files and dependency trees. Use one
   inventory implementation for producer and consumer. Detect orphan executable
   build files in the rebuild check. Record a new P0 verification generation.
2. Add explicit hashed prior-corpus/seal-registry inputs to the P1 builder.
   Preserve all prior P1 seals, not just old legacy-manifest labels. Record actual
   exposure separately from nominal split labels. Prevent final-to-train drift
   on extension. Prevent trained-to-final contamination when new teams bridge
   components. Quarantine such bridges with reasons until evaluation lineage is
   resolved; never silently reclassify them as clean final data.
3. Preserve aliases for historical family IDs while computing new component
   identities. Test order independence, incremental extension, duplicate sources,
   spread variants and mixed train/final bridge additions. Hash the seal registry
   into the new run manifest and require it during consumption.

## Work package 2: general source adapters

Start from `docs/research/team_diversity_candidates_2026-10-10.json`. Do not treat
it as a validated manifest. The existing `discover_candidates` assumes local
legacy manifests, a required Worlds structured archive and Pokepaste-only URLs;
factor those assumptions into one legacy adapter rather than forcing every new
source to masquerade as the old corpus.

Add source-neutral candidate records containing:

- Source collection, stable source record ID, original URL, event/date/player
  identifiers when published, original rules and claimed stat system.
- Exact raw bytes/structured record hashes, retrieval time and a receipt for
  each acquisition. Public OTS HTML is a valid original even without Pokepaste.
- Field-level observations: actual species/form, item, pre-Mega ability, moves,
  nature, allocation and whether each field was absent or explicit. Preserve
  unknowns through parsing; do not accept parser defaults as source evidence.
- All normalized fields and explicit conversion reasons. Resolve Mega-to-base
  species and ability from the pinned engine's held-item transition. Resolve
  regional forms and gender-sensitive forms explicitly. Never guess from a
  misleading base slug. Quarantine unresolved composition conflicts.

Priority order:

1. All 1,104 rows of the verified VGCPastes Champions tab, dropping the replica
   requirement and permitting missing allocations. Fetch only missing receipts.
2. Current-regulation MetaVGC teams across multiple events, not just another
   single-event dump. Begin with the captured records; verify public pagination,
   cap pages/requests, and freeze each source batch. Louisville is one event,
   despite the large advertised collection size.
3. Primary Limitless public team sheets across varied organizers, including
   smaller/off-meta events. Link cross-site copies by event/player/source lineage.
4. Curated event/replica reports only when the actual team link and source section
   are identified. Keep the 23 unclassified Victory Road links quarantined.

Use resumable caches, hashes, bounded timeouts, backoff and at most four concurrent
requests. Start with a recipe cap of 2,000 uncached paste/sheet requests and a
separate small discovery-page budget; stop and report yield at the cap. This is
an implementation default, not an instruction to exhaust the budget. Do not
truncate a source silently or count advertised totals as acquired records.

## Work package 3: deterministic, role-aware imputation

Do not infer missing team composition. The primary arm requires complete six-member
species/form, item, ability and moves. The new authorization covers stat assumptions.
Preserve a published nature whenever available. If nature itself is absent,
record a role-based assumed nature explicitly; do not describe it as known.

For each missing allocation:

1. Prefer a donor from the **training-only** source pool with the same species,
   relevant Mega stone/ability, offensive orientation, speed-control role and
   similar moves. Choose deterministically from a frozen donor pool. Never use
   development/final spreads to fit donor frequencies or tune this procedure.
2. If no suitable donor exists, use a versioned role template in Champions point
   units. Examples: fast attacker invests in the attacking stat and Speed;
   Trick Room attacker invests in bulk/offense and uses a speed-reducing nature
   only if nature is unknown; bulky support invests in HP and defensive stats.
   Set per-stat maxima and total budget from the selected rules. Allocate residual
   points deterministically; validate the final six stats independently. Do not
   import the conventional zero-IV convention into Champions rules that reject it.
3. For partial allocations, freeze observed coordinates and solve only remaining
   legal allocations. An explicit zero is known; absence of a whole line is
   unknown. Reject impossible partial constraints.
4. Optionally materialize two or three plausible variants per incomplete team,
   covering credible speed/bulk alternatives. Sample the base family first and
   the variant second so one OTS does not multiply its training weight. Keep all
   variants in that family's split. Report base teams and variants separately.

Fields to record per imputed member: original observed fields; `status=imputed`;
method/version; deterministic seed; donor semantic ID and donor-pool hash or
template ID; assumed nature if any; assumed points; unit label; and final stats.
Use a separate field for source-reported but unverified aggregator spreads.
Match any author-provided spread as source evidence; do not claim aggregator
defaults are independently verified tournament stats.

Do not divide conventional EVs by eight and call the result exact. If an older
source uses conventional EVs, explicitly solve for a legal Champions allocation
with a recorded conversion objective or put it in a separate converted-data arm.
Current-legal composition and source-rule compatibility still need validation.

Extend `scripts/selfplay_corpus_validator.js`, manifest schema and strict reader
together. Keep the existing known-only v1 corpus readable and unchanged. An
imputed candidate must pass all existing legality and independent-stat checks,
with imputation provenance replacing only the unavailable source-spread equality
requirement. Never label our generated spread `known` by setting the generated
paste as its own original. Separate observed-composition validation from inferred
stat validation.

## Work package 4: deduplication, seals and diversity

Apply composition family matching **before donor fitting and stat augmentation**;
ignore imputed spread/nature differences when assigning family identity. Reconcile
against every existing sealed family. Do not discard duplicate provenance: the
same team copied by an aggregator and a primary event is one data point with
multiple evidence sources.

Preserve the current conservative matcher for the first expansion. Report giant
connected components and edge reasons rather than weakening grouping to hit a
count. New components can use a frozen, deterministic split recipe; persist each
assignment immediately. Keep the achieved overall ratio visible when inherited
seals prevent 80/10/10. Exact ratio recovery is not a reason to reopen old final
families. Treat public historical baseline exposure as unknown unless established.

Measure distinct base teams, species rosters, composition families, events,
organizers, rules periods, archetypes, species/items/moves, Mega choices and
source/assumption quality **in the training split**, not only across all splits.
Also report acquisition-to-training yield and reasons for rejected/quarantined
records. Sample families before variants; add a configurable event contribution
cap so one large event does not dominate every batch. Tagging an archetype is not
the same as verifying a complete tactical strategy.

Suggested staged targets, subject to measured legal yield:

- Data pilot: at least 500 distinct training base teams across 200 families and
  five events/source groups; diagnose any underrepresented weather, speed-control,
  redirection, setup and Perish/trapping categories.
- Scale candidate: approximately 1,000–1,500 distinct training base teams, with
  at least 300 composition families and broader event coverage. These are project
  targets, not recovered author hyperparameters or a guarantee of ladder strength.
- If the targets are missed after the bounded import, report the actual pool and
  the limiting cause. Do not manufacture diversity with spread variants or remove
  holdout restrictions. A small pool can still support an explicitly small pilot.

## Work package 5: evidence and acceptance

Add focused tests for the two review findings, missing/partial/zero allocations,
known nature preservation, deterministic donors/templates, no sealed donor access,
conventional-EV rejection or explicit conversion, Mega/form normalization, source
conflicts, primary-vs-aggregator deduplication, variant weighting and split inheritance.

Validate every admitted team with the exact current-format reference engine and
independent stats. Run bounded smoke games once the P2 decision contract is ready;
legality alone is not a complete gameplay test. Regenerate the mechanics inventory,
list newly required effects and opaque callbacks, and inform P3 of those additions.

Write a new `P1B_REPORT.md` with source receipts, actual unique/train-family yield,
achieved splits, event/archetype coverage, imputation fractions, normalization and
rejection counts, regression results, engine/corpus/donor/seal hashes and remaining
limitations. Hash all inference-affecting imputation configuration. Preserve exact
raw originals beside the new corpus. No old report or build directory is replaced.

The review deliverable itself does not fix the implementation findings, run this
import, or certify 1,099 new legal teams. Those are the explicit next implementation
tasks for the receiving agent.
