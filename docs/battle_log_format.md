# Battle archive format: PCB Battle Log 1.0

Status: **v1 core and direct-recorder adapter implemented**. Written 2026-09-18;
first implementation 2026-09-19. The strict Showdown exporter and non-direct
adapters remain future work.

This is the contract for battle logging across Champions capture, OCR, Showdown
imports, simulation, and policy evaluation. The direct recorder uses it now;
other existing writers and readers keep their current contracts until migrated.

## Decision

Keep **one canonical JSON Lines file per battle**, named `battle.pcb.jsonl`, and
gzip it after finalization as `battle.pcb.jsonl.gz`. Each line is a JSON object.
Store battle actions in their original Showdown protocol form when that form is
supported by the evidence. Store metadata, uncertain observations, decisions, and
capture failures as typed records alongside them.

Include a short human-readable `summary` on meaningful records by default, and
write a readable `battle.txt` alongside the archive during capture and at export.
The transcript can be discarded and regenerated for compact long-term storage.
Offer a separate, strictly validated
`battle.showdown.log` export for compatible consumers. Both are derived views,
not additional sources of truth. A compact archive should remain useful without
the original screenshots or capture journal.

This balances the requested properties:

- **Battle detail:** familiar moves, switches, HP, statuses, effects, turns, and
  results, plus preview and revealed team information when available.
- **Useful context:** format/rules, game build, producer versions, perspective,
  sources, uncertainty, policy choices, and capture completeness.
- **Small size:** metadata once, meaningful changes only, optional diagnostics,
  and standard gzip compression.
- **Readable and parseable:** ordinary UTF-8 JSONL with inline plain-language
  summaries, visible protocol strings, and a default turn-by-turn transcript.
- **Longevity:** versioned envelopes, open identifiers, explicit extensions,
  immutable historical rules, and conservative handling of unknown mechanics.

JSONL is a little more verbose than plain protocol text; gzip addresses repeated
keys without inventing a custom parser. A giant JSON array complicates live
append and crash recovery. SQLite/Parquet can be downstream indexes and analysis
formats; neither is the archival interchange format.

## What the archive promises

The default archive is a **record of what was observed and known**, with enough
context to interpret it later. It does not promise a complete simulator replay,
exact RNG reproduction, or reconstruction of every model input. Those require
additional evidence and explicit replay profiles.

It must distinguish these facts:

1. A subtitle suggested an event.
2. A validator accepted a battle event.
3. A tracker applied some evidence under a particular policy.
4. A policy recommended an action.
5. An executor submitted an action, or the game acknowledged it.

None implies the next. In particular, accepted archival events do not confer
live state authority or permission to send input. The direct-reader path retains
its current `state_authority=false`, `command_ready=false`, and no-tap boundaries.

## Files and scope

One file contains one battle and one viewpoint. A player-view archive may mix
public events with that player's private facts; an omniscient archive must be
explicitly labeled. A capture session
may contain many battles; give each a separate `battle_id` and retain the common
`session_id`. A reader restart is a new source epoch, not automatically a new
battle. Uncertain battle boundaries must be marked, not silently joined.

The only required retained file is `battle.pcb.jsonl.gz` (or the open JSONL file).
Optional attachments live beside it under relative paths: decision inputs,
screenshots, raw observations, or an original imported replay. Record attachment
role, media type, size, SHA-256, retention class, and availability in an `artifact`
record. Attachments must not be needed to understand an ordinary event. References
must not contain credentials, host-specific absolute paths, or `..` traversal.

Large raw journals, video, repeated world graphs, and frame images remain debug
artifacts. Do not silently delete existing captures as part of this proposal.

## Encoding and common envelope

Use UTF-8 without a BOM, LF endings, one JSON object per line, and a final LF.
JSON escaping handles quotes, Unicode, and embedded newlines inside strings.
Duplicate JSON keys, NaN, and Infinity are invalid. Object key order carries no
meaning; writers use a consistent order for readable diffs. Suggested display
order is `seq`, `kind`, `summary`, `t_ms`, `turn`, `source`, then payload fields.

Every record requires:

- `seq`: integer, starting at 0 and increasing by exactly 1; the stable record
  identifier within this file. Cross-file references use `(archive_id, seq)`.
- `kind`: record type, defined below.
- `t_ms`: nonnegative integer elapsed milliseconds on the archive capture clock,
  or `null` if unavailable (for example an imported replay). This is when the
  information became available, not a claim about the game's execution clock.

The first record is `header`; the final record, if present, is `end`. The header
has `t_ms: 0`. Other records can add `turn` (positive integer, or `null` for unknown),
`source` (a declared source ID), and `visibility` (`public`, `p1`, `p2`, or
`omniscient`). Use the header's visibility only when a row omits it; source,
turn, and acceptance must never be inherited from the preceding row.

`summary` is optional in the schema but emitted by the default archive profile
for events, observations, decisions, identity changes, and health transitions.
It is a short plain-text description of that record, generated from templates
and facts available at its sequence. It is display-only: parsers never extract
battle state, identity, or authority from it. Raw captured text remains in the
observation payload, distinct from a generated summary.

Store rendering context once in header `rendering`, with `language`, `viewpoint`,
and `renderer` version. A summary inherits its record's visibility. Redaction or
perspective changes must regenerate or remove it, including summaries in headers
and correction replacements. Do not copy a private description into a public
export. Corrections must replace or drop stale summaries, and corrected views
regenerate any later descriptions that depend on corrected facts. Unknown
events get a neutral summary such as "Unknown effect observed" and keep the raw
payload; the renderer must not guess mechanics or participants.

Optional fields are omitted when not supplied. An explicit `null` means unknown,
never zero, empty, false, or confirmed absence. In a partial update, omission
means unchanged; `null` means invalidate the previously known value. Known
absence uses a typed value such as `{"state":"absent"}`.

Use JSON numbers only within the exact integer range `-(2^53-1)..(2^53-1)`.
Nanosecond timestamps and native identifiers that exceed it are decimal strings.
Preserve source sequence/clock details only when useful for evidence or replay.
The writer owns a monotonic elapsed clock across source restarts. After a writer
restart without a trustworthy clock bridge, use `t_ms: null` and record the clock
discontinuity; never reset elapsed time to zero within the same archive.

## Header: context written once

Required header fields beyond the envelope:

- `schema: "pcb.battle"`, `version: "1.0"`.
- `archive_id`, `battle_id`, `session_id`: opaque string identifiers; `session_id`
  can be `null` for a standalone import. An export or offline reinterpretation
  receives a new archive ID while preserving battle identity.
- `created_utc`: RFC 3339 UTC timestamp for archive creation. Optional
  `battle_started_utc` records actual battle start when known.
- `producer`: writer name, version, and code revision (`null` if unknown);
  include a dirty-tree marker when relevant. Pin parser/normalizer versions too.
- `format`: game, game version/build, battle type, regulation, Showdown format ID,
  dex revision, and rules snapshot or content-addressed rules artifact. Unknown
  values are explicitly `null`; empty `rules: []` means a known empty rule set.
- `perspective`: viewpoint (`public`, side ID, or `omniscient`) and
  `local_side` (side ID or `null`). `visibility` declares the file's default scope.
- `sources`: map of source IDs to type, version, epoch, and clock description.
  Examples of types: `showdown`, `direct`, `ocr`, `manual`, `simulator`.
- `required_features`: array of semantic extension IDs needed for safe state
  replay. Empty means the baseline schema is sufficient, not that coverage is
  complete. Later `feature` records can add requirements before their first use.

Optional context includes match/series/game number, locale, anonymized player
labels, ratings, preview/brought-team details, team fingerprint, model/checkpoint
hash, engine revision, and capability/validation policy IDs. Record only facts
available at that time. Later revelations belong in later records, preventing
future opponent information from leaking into earlier decision reconstruction.

For ranked live capture, resolve regulation and format from
[`config/regulation.py`](../config/regulation.py) at battle start. Persist the
resolved values and rules/dex identity. Imports retain their original format;
old archives must never be reinterpreted using today's `CURRENT_REGULATION`.
Do not embed current format literals or team directory names in a new writer.

## Record types

### `event`: an accepted, representable battle event

Required payload: `source`, `line`, `validation`. `line` is **one** Showdown
battle-protocol line without a physical line terminator. `validation` identifies
the policy/version that accepted the event. `evidence` optionally contains
source references such as `{"source":"direct-1","seq":413}`; an exact original
line ordinal serves the same purpose for imported Showdown logs.

Optional `bindings` maps roles such as `actor`, `target`, or `subject` to stable
entity IDs. Optional `event_group` joins several records describing one resolved
action. The protocol line owns battle semantics; bindings only associate its
participants with persistent IDs. Contradictions invalidate the event. Avoid
storing another full parsed JSON copy of the same move or effect.

Do not put candidate or guessed events here. `validation` records archival
acceptance; it does not override runtime authority checks. Preserve protocol
tags and arguments, including information the current parser does not use.

Showdown uses pipe-delimited battle messages and positional Pokémon identifiers;
its switch messages include identity, details, and HP/status. Those semantics
are the external compatibility reference, not the existing subtitle renderer.
See the upstream [simulator protocol](https://github.com/smogon/pokemon-showdown/blob/master/sim/SIM-PROTOCOL.md).
Pin the actual protocol/engine revision in an implementation, rather than relying
on a moving upstream document.

### `observation`: evidence that is not an accepted event

Required payload: `source`, `topic`, `data`, `assessment`. `assessment` is one of
`observed`, `candidate`, `inferred`, `conflicted`, or `rejected`; it must be explicit.
Useful topics include subtitle, HP sample, partial send-out, unknown native
effect, ownership conflict, and legality restriction. `reason`, confidence,
entity/position references, and evidence references are optional.

Store short original text when it is the only evidence or is unresolved. A
confidence value is not an authority flag. An unknown native code is preserved
with its source namespace and game build, never assigned a guessed meaning.

An HP sample can carry
`{"entity":"mon-1","hp":{"value":73,"scale":100,"precision":"displayed"}}`.
Exact HP instead uses `{"current":146,"max":200,"precision":"exact"}`.
An unreadable sample uses `hp: null`. Do not invent exact opponent HP, round-trip
a percentage into an exact stat, or invent a damage event from two samples with
unknown intervening actions.

### `entity`: persistent identity and position facts

Required payload: `source`, `entity`, `data`, `assessment`. IDs such as `mon-1`
are battle-local opaque identifiers, independent of species, nickname, roster
index, screen location, or native pointer. Accepted facts use
`assessment: "accepted"`; uncertain associations use `"candidate"`.

`data` can contain side, roster index, species/form identifiers, display name,
or position assignment. Position uses a Showdown-style side/slot, e.g. `p1a`.
Explicitly clear a departed entity's position before assigning a replacement.
Position assignments supplement the protocol for joining evidence; `event`
switches remain the semantic battle transitions. A conflict blocks replay until
resolved. Mid-battle capture can initialize known occupancy with entity records
without fabricating earlier switch events.

Position and identity are different: switching, Ally Switch, Transform, Illusion,
and form changes must not silently create or merge roster members. An unresolved
opponent receives a provisional entity ID. Later identity resolution refers to
that ID; merging two provisional IDs requires an explicit correction. Never use
species alone as a key or assume two active slots, six roster entries, or only
two sides throughout the storage schema.

### `decision`: intent, kept separate from the battle history

Required payload: `source`, `decision_id`, `phase`, `based_on_seq`, `data`.
Phases are `recommended`, `submitted`, `acknowledged`, `rejected`, or `cancelled`.
`based_on_seq` identifies the latest archive record available to that decision.
Later phases refer to the same decision ID. Retries carry an `attempt_id` so one
acknowledgement cannot imply that every submission succeeded.

Store semantic actions (actor, move/switch, targets, mechanic ID), policy/config
identity, and concise blocking/error reasons. Numeric model action indices may
be supplemental, with an action-codec version. Do not make today's tensor shape
or mask size part of this format. Executed `event` records describe game outcomes;
the policy's recommendation never becomes a move event by itself.

Exact policy replay is an opt-in attachment profile: preserve the input state,
mask, feature/action codec versions, model/config hashes, and RNG information
where applicable. A hash alone verifies an input but cannot reconstruct it.

### `health`, `source`, and `feature`: changes in capture or interpretation

`health` requires `source`, `status`, and `reason`; optional fields describe an
affected sequence/time interval and lost count. Record transitions such as reader
disconnect, stale data, source conflict, missing interval, fallback, and recovery.
Use `status: "gap"` with unknown bounds/count explicitly `null` if necessary.
Recovery does not repair earlier missing history or restore state without a
validated baseline. Repeat identical warnings only as a count summary.

`source` declares a new source ID with the same descriptor shape as in the header,
before use. Restarts get new IDs/epochs. `feature` requires `id`, `version`, and
`required_for_state`; it declares an extension before the first associated row.

### `correction`: append-only retraction or replacement

Required payload: `target_seq`, `reason`, and `replacement` (a replacement record
body or `null` to retract). The target must be an earlier semantic record in this
archive, not a header, terminal record, or correction. A replacement includes
its own `kind` and all applicable payload fields, without `seq` or `t_ms`.
Further corrections address the same original target; the latest one available
at the selected cutoff wins. Retain all evidence and validation provenance.

Two explicit views are possible: **as known at sequence N**, applying only
corrections available by N, and **latest corrected**, applying all corrections.
The replacement occupies the target's semantic position. Do not use corrected
future knowledge to reconstruct a past policy input. Late evidence that inserts
an event elsewhere in history requires a new derived archive with parent/hash
references and ordering justification; a correction is not an arbitrary reorder.

### `artifact`, extension records, and `end`

`artifact` requires `id`, `role`, `path`, `media_type`, `bytes`, `sha256`,
`retention` (`keep` or `debug`), and `availability` (`present`, `external`, or
`unavailable`). Use `null` for unknown size/hash. Missing optional debug evidence
must not prevent reading the core battle, but can prevent exact replay.

Extensions use `kind: "ext.<namespace>.<name>"`, a declared `feature` ID,
`version`, `source`, and `data`. Their spec defines additional required fields.

`end` requires `capture_status` (`complete`, `partial`, or `aborted`),
`outcome` (`win`, `tie`, or `unknown`), `winner` (side ID or `null`),
`coverage` (start seen, end seen, and known gaps), `record_count`, and
`content_sha256`. `record_count` includes the end record. The digest covers the
exact uncompressed UTF-8 bytes of every preceding line, including LF, excluding
the end record; it is not a signature. Optional fields summarize turns, duration,
unknown event/mechanic counts, and omission counts.

Outcome and capture quality are independent. A recording can miss early turns
but observe a win. Stopping the recorder is not a tie, loss, or game completion.
`complete` requires observed start/end and no known capture gaps; even that does
not claim every hidden fact is known or that every event is representable.

## Ordering, deduplication, and incomplete capture

`seq` is append/knowledge order, not inferred move order. Timestamps can tie;
source clocks cannot be compared without a documented mapping. Source sequence
numbers remain scoped to their epoch. Imported logs preserve their original
line order and use `t_ms: null` when elapsed times are unavailable.

Emit `event` only where the battle order is established. A late history panel or
ambiguous simultaneous observation belongs in `observation` until order and
identity are resolved. Never sort by wall clock, subtitle text, or turn number
to invent causality. Keep duplicates from different sensors as evidence for one
accepted event. An uncertain duplicate remains an observation.

Deduplicate repeated captures of the same occurrence using source epoch,
occurrence ID/transition, and ownership context. Do not globally deduplicate by
text: two identical Protect messages on different turns are two events. Polling
heartbeats and unchanged snapshots are omitted. HP animation samples can be
coalesced only under a reviewed settling rule; retain real multi-hit damage,
recoil, healing, and damage/heal transitions separately when observed.

For a late attachment, record known current state and missing-start coverage.
Never synthesize a full team preview, turn 1, move target, result, or historical
switch merely to satisfy an existing parser.

## Readable view and Showdown compatibility

### How Showdown handles readability

Showdown's raw battle protocol uses compact lines such as
`|move|p1a: Incineroar|Fake Out|p2a: Rillaboom`. The client converts protocol
arguments into prose using `BattleTextParser`, templates, language, and player
perspective. `BattleLog` displays the result and adds turn headings. Thus the
readable battle history is a rendered view of structured events; ordinary move
events do not need a second stored English sentence.
Sources: [text parser](https://github.com/smogon/pokemon-showdown-client/blob/master/play.pokemonshowdown.com/src/battle-text-parser.ts)
and [battle log renderer](https://github.com/smogon/pokemon-showdown-client/blob/master/play.pokemonshowdown.com/src/battle-log.ts).

Our extra provenance and uncertainty fields make the archive more visually dense
than raw Showdown protocol. Inline summaries let someone inspect it without a
special viewer. The transcript provides comfortable reading without JSON keys.
Both use deterministic templates, not an LLM paraphrase of the battle.

For example, the same record has three useful representations:

```text
Protocol:   |move|p1a: Incineroar|Fake Out|p2a: Rillaboom
Summary:    Incineroar used Fake Out on the opposing Rillaboom.
Transcript: [Turn 3] Incineroar used Fake Out on the opposing Rillaboom.
```

Storing a short summary duplicates a little information. That is an intentional
readability tradeoff; measure its compressed cost instead of assuming it is free.
An explicit minimal-storage export may omit summaries and the transcript while
preserving every structured record. Readers must work with or without summaries.
Do not insert comment lines or a free-text preamble into JSONL: every line remains
valid JSON. A separate human-first mixed syntax is unnecessary.

### Default transcript and strict exports

`battle.txt` starts with date, players/perspective, format, outcome, and capture
quality. Group accepted events by known turn and show unresolved observations
with labels such as `[candidate]`, `[unknown turn]`, or `[capture gap]`. Include
brief decision notes when present, explicitly labeled `[recommendation]`,
`[submitted]`, etc.; a reader may hide these. This is the everyday human view.
The JSONL includes summaries for quick inspection with a text editor too.

Treat the transcript as a derived file with its source archive ID, view/correction
cutoff, perspective, language, and rendering version in the header. Rebuild it
from the archive if interrupted, stale, or corrected. Never let a transcript
write failure discard or invalidate canonical records. An open archive must show
"Outcome unknown; capture not finalized" rather than imply a finished battle.
Do not derive "lost 12%" from a lone 88% HP reading without a known prior value.

The strict exporter chooses a correction cutoff and visibility perspective,
resolves identities, validates protocol grammar/order/required fields, and emits
accepted protocol lines only. It writes a small `export_report.json` containing
the source archive hash, exporter version, selection/cutoff, omitted record IDs
and reasons, and compatibility result. Metadata never appears as invented
Showdown commands or comments inside the strict export.

Two export modes must be explicit:

- **Excerpt:** compatible individual protocol lines, potentially incomplete;
  label it as an excerpt in its filename/report. No replay/training claim.
- **Replay:** refuse export if missing initial state, unresolved order/identity,
  gaps, unsupported state-changing events, or other target-parser requirements
  prevent a faithful replay. Passing syntax checks alone is insufficient.

For doubles, persist source-side orientation and validate the mapping to
Showdown positions. A screen's left opponent is not automatically `p2a`.
If required identity/HP/target information is unknown, retain an observation
instead of padding a line with invented values. Arbitrary text containing pipes
must be handled by protocol-aware field rules; JSON escaping alone does not
make a protocol field valid. Render free text as text, never executable HTML.

Showdown imports must select a documented public/player view before recording
private requests or private/public split messages. Record the selected scope;
never combine both alternatives into double events or expose opponent-private
data in a public export. Ratings, names, exact own-team details, and decisions
can be private. Sharing produces a separate redacted archive and recomputed
hashes; filtering must also redact identity and metadata records, not just moves.

## Future Pokémon, mechanics, and pipeline changes

Separate three kinds of evolution:

1. **New content:** species, forms, moves, abilities, items, and effects use
   namespaced string IDs plus optional display names and pinned dex identity.
   Do not encode them as closed storage enums or today's vocabulary indices.
   Preserve unknown IDs; interpretation waits for a compatible dex/adapter.
2. **New mechanics:** use the supported Showdown representation when available.
   Otherwise declare a versioned semantic extension, for example
   `pokemon.mechanic@1`, with mechanic ID, subject, phase (`activate`, `update`,
   `end`), and parameter object. A hypothetical Gigantamax implementation could
   carry `mechanic: "pokemon:gigantamax"`, an observed form, and a known remaining
   duration. It must not presume that mechanic is currently available in
   Champions. Retain unknown effects without translating them into Mega flags.
3. **New pipeline:** reader, parser, rules, engine, model, codec, and state schema
   versions are independent metadata. Replacing OCR, altering policy tensor
   shape, or adding a perception backend should not change battle-log syntax.

For the hypothetical mechanic above, declare the feature as
`required_for_state: true`. An old reader may show the rest of the transcript
and preserve the raw extension, but must stop claiming accurate state replay
or training eligibility from that point. Generic form/HP changes alone may not
capture the new mechanic's rules. If both a semantic extension and protocol
projection are retained, the projection is an attachment/view, not a second
state-changing event in the canonical stream.

Envelope versioning is `MAJOR.MINOR`. Add optional descriptive fields in a minor
version; changing existing semantics or required baseline fields requires a
major version. Within a supported major, preserve unknown optional fields.
Unknown record kinds, protocol commands, or features may be displayed/preserved,
but cannot be assumed harmless for state. Only explicitly supported decorative
extensions can be ignored by replay. A reader facing an unsupported major offers
raw inspection only. A newer minor alone is not a replay-compatibility guarantee.

Never rewrite the only copy of an old archive in place. A migrator records parent
archive ID/hash, tool version, assumptions, and losses in a new header. Keep the
original. Newly decoded native IDs generate a derived interpretation rather than
retroactively pretending the old pipeline knew their meaning.

## Size and retention policy

Default **archive profile**: header, semantic events, essential identity changes,
unresolved/unknown evidence, capture health transitions, concise decisions when
a policy is present, short human summaries, and end record. The default writer
also creates the regenerable transcript. Do not repeat full snapshots, full teams,
model logits, masks, screenshots, or code/config blobs on every frame or turn.
Full team data known to the local player may be stored once with private scope.

Optional **reproducibility profile** adds versioned decision-input/checkpoint
attachments. Optional **debug profile** retains raw evidence. These profiles
extend the same format; debug logging is not a prerequisite for normal archives.

Initial sizing target: **under 100 KiB gzip for a typical 10–20 turn battle**,
excluding attachments. This is a design budget, not a measured result or a hard
cap. As an estimate, 300 records averaging 300 bytes are about 88 KiB before
compression; verbose metadata and observations can make a battle larger.
Benchmark short/long, OCR/direct, and imported games before setting actual limits.
Retain semantically necessary events even if the target is exceeded.

If storage limits force dropped evidence, emit a gap/omission summary and mark
partial coverage. If no further record can be written, absence of `end` already
signals an unfinalized archive. Never silently truncate to meet a size target.
An optional catalog can index date, battle ID, result, format, tags, and path;
it must be rebuildable from archives and need not be stored in every file.

## Durability and validation

Append whole lines through one ordered writer. Flush at decision/turn boundaries,
health changes, and shutdown; choose fsync frequency as an explicit durability
setting. Persist ordering and evidence before claiming an event was archived.
An interrupted final line may be ignored for inspection with an explicit
truncation warning. A malformed interior line, missing/duplicate sequence, invalid
reference, or digest mismatch is corruption: do not silently skip it for replay.

Missing `end` means unfinished capture. A valid `end` proves a finalized file,
not that the battle capture was complete. A footer hash detects accidental edits,
not adversarial tampering or trusted source authenticity. Reader limits should
bound line length and decompressed size without trusting compressed file size.

After closing, compress into a temporary sibling, stream-decompress and validate
it against the original, then atomically install the gzip file. Remove the
uncompressed duplicate only after successful verification under the retention
policy. Failed compression leaves the original readable. Deterministic exports
use stable serialization and gzip `mtime=0`/no variable original filename.

## Adoption in this repository

Current touchpoints, inspected when writing this design:

- [`battle_archive.py`](../src/battle_archive.py) implements the streaming v1
  envelope, semantic validation, terminal digest, readable transcript, and
  deterministic verified gzip finalization. The corresponding per-record JSON
  Schema is [`battle_archive_v1.schema.json`](schemas/battle_archive_v1.schema.json).

- [`direct_battle_log.py`](../src/cv_bridge/direct_battle_log.py) writes
  `battle.pcb.jsonl.gz` and `battle.txt` from native subtitle changes. Parsed
  interpretations remain candidate observations until order and identity are
  independently validated; unparsed subtitles are retained as observations.
  It is a conforming partial archive, not a strict replay.
- [`direct_reader.py`](../src/cv_bridge/direct_reader.py) owns `events.jsonl`,
  sequence numbers, host clocks, and recorder lifecycle. This supplies evidence
  references; the canonical archive does not replace the live ingest journal.
- [`battle_event_pipeline.py`](../src/cv_bridge/battle_event_pipeline.py) owns
  OCR interpretation and validation. Preserve its distinction between candidates,
  validation, and actual tracker application.
- `deploy_session.py` (removed with the emulator tap bridge in December 2026) grouped
  per-battle artifacts and metadata; see git history if archive-per-battle grouping is revived.
- [`replay_parser.py`](../src/doubles/data/replay_parser.py) consumes protocol
  text with dataset/tracker assumptions. Keep it behind a compatibility adapter
  and eligibility gate; do not feed mixed JSONL or partial exports into it.

Suggested implementation order:

1. Freeze the v1 contract, add JSON Schema plus semantic validators, and check in
   small synthetic fixtures. Test the schema without loading a game or model.
2. Implement a streaming writer, reader, transcript renderer, and strict
   exporter as a shared logging module independent of OCR, Frida, and tensors.
3. Add opt-in adapters for existing direct/OCR captures and Showdown imports.
   Write alongside current logs; preserve unparsed subtitles and unknown IDs.
   Mark legacy-derived files partial unless source evidence proves completeness.
4. Validate on retained recordings offline, comparing accepted events, evidence,
   warnings, and compressed sizes. Do not recapture a battle just to test storage.
5. Integrate per-battle lifecycle and policy decision summaries, then enable the
   archive by default only after parity checks. Existing debug journals remain
   optional according to their runtime and evidence requirements.

Acceptance cases before calling v1 implemented:

- A known complete Showdown fixture retains protocol order/tags and exports to
  the pinned replay consumer without semantic change.
- Doubles switches, repeated species/nicknames, position swaps, form changes,
  fainting, HP precision, and repeated identical moves retain correct identity.
- Unparsed text, ambiguous targets, unknown IDs/mechanics, late observations,
  direct/OCR conflicts, fallback, restart, and missed beginning/end remain honest.
- Corrections yield distinct correct as-known and latest-corrected views;
  decision replay cannot use facts learned after `based_on_seq`.
- Public/private views do not leak hidden information or duplicate split events.
- Summaries/transcripts preserve uncertainty and visibility, update after
  corrections, and never affect state parsing. Omitting summaries leaves the
  same semantic history; transcript failures leave the archive intact.
- Unknown optional fields survive round trips; unsupported semantics block state
  replay. Old archived regulations remain unchanged when current config changes.
- Truncated tail, malformed middle, bad digest, missing attachment, and failed
  compression produce explicit outcomes without losing the original.
- Typical and long captures are measured for size and streaming memory use;
  reducing size never drops an event silently.

## Example and reference

[`examples/battle_archive_v1.jsonl`](examples/battle_archive_v1.jsonl) is a small,
synthetic **open, partial archive** illustrating metadata, entity identity,
Showdown events, an uncertain observation, a policy recommendation, and a capture
gap, with inline human summaries.
[`examples/battle_archive_v1.txt`](examples/battle_archive_v1.txt) illustrates the
matching default transcript; it is hand-authored documentation of the intended
renderer output, not evidence that the renderer is implemented.
The archive deliberately has no `end` or invented outcome and is not a complete
battle replay. Its null format revisions are illustrative unknowns, not values a
live writer should use when the actual configuration is available.

The format decision is ours. Upstream syntax reference, checked 2026-09-18:
[Pokémon Showdown simulator protocol](https://github.com/smogon/pokemon-showdown/blob/master/sim/SIM-PROTOCOL.md).
