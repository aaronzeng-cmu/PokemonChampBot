# P2 offline reference environment contracts

This is a local correctness oracle backed by the P0 verified Showdown image.
It is isolated from the existing helper/live bridge, collector, codecs and
matrix search. Nothing here connects to a server, emulator or ladder. The
format is resolved by Python from `config/regulation.py`; a stale corpus or
engine binding fails before diagnostics. This contract currently supports
Champions doubles, six-member input teams and the engine's ordered preview size.

All contract choices, seeds, actor defaults, bounds and the codec extension are
project designs. The source dossier discloses a reference simulator, fast
backend and self-play approach; it does not disclose these implementation
details or hyperparameters. This environment does not establish strength or
performance replication.

The 2026-10-11 P2 review correction is recorded in `P2_REVIEW_FIXES.md` and
`tmp/selfplay-p2-reference-04/`. The v1 DTO schemas and request-slot-v2 codec
remain, but public-state semantics and OTS fields are corrected. Pin runtime
hashes, not the schema name alone; the earlier run remains historical evidence.

The subsequent Illusion item/move review fix is frozen separately in
`tmp/selfplay-p2-reference-08/`. Read `P3B_ADMISSION_FOUNDATION.md` for that
correction and the admission checkpoint. `player-knowledge-v2` adds appearance
attribution journals. Older snapshots must use their original frozen oracle;
the current restore rejects them before mutating the environment. Run 04 and
the original P3a campaign retain their original source and evidence unchanged.

## Boundaries

- `FullBattleState` (`full-battle-state-v1`): trusted simulator snapshot,
  including hidden sets, PRNG, queued/pending actions, exact requests,
  knowledge, revisions, counters and terminal-reward delivery state.
- `PlayerKnowledge` (`player-knowledge-v2`): persistent protocol observations
  for one player. Split HP messages are filtered before ingestion. Original
  public nicknames are mapped to first-seen opposing identities; private roster
  indices are never opposing actor IDs. The internal alias dictionary is omitted
  from observations. Public event history survives switches and fainting.
- `Observation` (`observation-v1`): own roster/sets/points/stats/HP/PP, own
  request menu, perspective-relative public knowledge and optional open sheet.
  No simulator pointer, seed, state hash, queue, opposing pending action,
  source/team/family hash, computed damage or speed recommendation is included.
- `DecisionRequest` (`decision-request-v2`): own phase, revision, preview orders
  or per-slot actions plus complete feasible joint pairs. IDs are local revisions,
  not hashes of private state. A private correction changes only its recipient's
  revision and menu.

The Python `ReferencePool` is trusted orchestration. An actor receives only an
`ActorView`, not the pool, engine, both perspectives, snapshot, step result or
another actor's submission. The pool's `batch` returns separate success/error
records for independent operations; callers must inspect every record. A batch
is a transport optimization, not a transaction across environments. A single
environment's `step` is atomic across its two players.

CTS exposes public preview details/species, not opposing items, abilities,
spreads, natures, moves or selection. OTS additionally exposes six sheet entries
derived from the pinned engine's public `showteam` output: species, item,
ability, moves, nature, gender and level. Conditional mechanic fields
(`gigantamax`, `teraType`, `hpType`) are retained when published. Entries and
moves are sorted independently of private roster ordering. Points, IVs, names,
roster indices and the selected four are excluded. Published sheets are frozen;
changing later private truth does not revise them. This corrects the earlier
OTS nature restriction to match this Champions engine, without claiming it was
disclosed by the author.

Side-condition arguments and side annotations normalize to `ally`/`foe`
without creating creatures. Pokemon arguments and `[of]` Pokemon annotations
can identify bench members without an active-slot letter. Public appearances,
including genuine bench-target events, provide opposing brought evidence.
Ordinary switches clear public stages and volatiles. An annotated Baton Pass
carries observed stages and eligible observed volatiles using the pinned static
Dex's existence/`noCopy` rules; Shed Tail carries only observed Substitute.
Presentation markers such as typechange do not become transferable engine
volatiles. This reads no opposing volatile truth, hidden durations or stats.

Illusion `replace` corrects identity without resetting HP/status/stages/volatile
observations. The old appearance is marked `reconciled-appearance` with
`reconciled_to`; the new identity retains `appearance_history`, including its
previous details and public reveal evidence. The old appearance is historical,
not independent evidence of another brought Pokemon. Current-entry move
observations carry across; older observations about the disguise remain in
history. Identity-specific moves, item acquisition/consumption and ability
revelations are journaled with a local appearance ID, public event index,
turn and original normalized event fields. A reveal moves only the corrected
entry's journal rows to the revealed identity, then rebuilds both identities'
knowledge in event order. Earlier genuine teammate observations survive;
the real teammate's subsequent entry cannot inherit Zoroark's moves or consumed
Sash. Previously observed genuine teammates retain their independent brought
evidence. Public correction links preserve audit ownership while raw history
remains unchanged. The journal reads no hidden item, move or ability truth.
Quantized HP intervals remain uncertain. Illusion and Transform
appearances are otherwise uncertain; a seen entity is not a certified private
roster slot. Own brought members and original unbrought members remain distinct.
`perfect_information_diagnostic` explicitly
adds truth and is forbidden in the normal CTS/OTS diagnostic recipe.

## Actions and masks

`request-slot-v2` has 147 codes per active actor slot. Pass is 0; stable own
roster switches `r0`–`r5` are 1–6. Codes 7–106 retain the previous codec's block
arithmetic: four request move slots, five relative targets (-2,-1,0,+1,+2), then
none/Mega/Z/Dynamax/Tera blocks of 20. Codes 107–126 and 127–146 reserve Mega X
and Mega Y, exposed only when the reference request offers them. Z/Dynamax/Ultra
requests fail explicitly in this contract rather than silently losing mechanics.
The selected regulation currently exercises ordinary Mega requests.

This is **request-slot indexing**, with a `move_id` on each legal semantic
action; it is not compatible with older alphabetically ordered policy tensors
merely because codes below 107 share block arithmetic. Checkpoints need a
versioned adapter before reuse. Canonical actions contain actor slot and kind,
then roster identity or move slot/ID, relative target and mechanic. Target 0 is
engine default only for request types that do not require an explicit target.
Side/slot/roster permutations require explicit target and roster remapping.

Preview selects a complete ordered bring-four, including both leads and bench
order (360 choices in the current format). The engine does not fill a partial
selection. Switch IDs remain stable through preview reordering and subsequent
switches; translation to current engine positions happens only at submission.

Joint pairs forbid duplicate switch-ins and duplicate use of a side's mechanic.
Forced replacement uses exactly the available required switches. A pass exists
only for an inactive/fainted/commanding actor, an unrequested replacement slot,
or the engine's forced-pass shortage. The first mask contains only actions with
a nonempty conditional second mask. Wait/terminal have no policy action tensor;
there is no all-masked softmax or fabricated pass. Struggle/recharge are real
request moves, not passes.

Masks use the own request and static target geometry. They do not oracle-filter
hidden immunity, opposing HP, hidden trapping/disable, possible switch-ins or
outcomes. The reference accepts some target labels even if that foe slot has
fainted, with engine retargeting during resolution. This is distinct from
selecting an absent own actor. Ineffective actions remain legal when the actual
request allows them (including Fake Out on a later turn).

## Decisions, transitions and search continuations

`advance_until_decision()` returns the current real decision/terminal. It never
chooses. `step([p1_choice, p2_choice])` requires both actor submissions at a
simultaneous boundary and null for a waiting side. It validates both DTOs before
changing state, uses the engine's `side.choose` without committing, then calls
`commitChoices` exactly once. It stops at an actual move, pivot, replacement or
terminal request, including a pivot before remaining queued moves execute.

A hidden trapping/disable rejection can legitimately correct the player's menu.
The wrapper restores all truth/PRNG/choices/knowledge, applies only that player's
corrected request, increments only that private revision and returns zero reward.
The other view stays identical. Illegal/stale semantic submissions and contract
disagreements roll back and raise. The trusted controller delivers only the
affected actor's correction, never the other player's attempted choice/error.

`resolve_complete_turn` has an ordinary-move root and requires a named, bounded
continuation policy. Every real interruption invokes that policy on a single
actor view and records its identity, actions, phases, acceptance and correction.
It stops at the next ordinary turn or terminal. A rejected root returns the
corrected request without pretending a turn completed. A continuation correction
is retried through the explicit policy; a policy error/cap restores the root.
No default continuation is installed, and existing matrix search remains isolated.

Counters distinguish accepted boundaries, successful player decisions, preview
decisions, interruption decisions, private rejections and completed turns.
Intermediate rewards are zero; terminal delivery is win +1/loss -1/tie 0 once.
Repeated observation does not re-deliver reward; acting after terminal fails.
Decision-cap truncation is reported separately and never called a draw.

## Knowledge, uncertainty and snapshots

The Node projector consumes each new protocol event once. Python receives JSON
structures, not repeatedly parsed battle text. Retained events are typed fields
and perspective-relative identities. Public weather/terrain, side conditions,
Trick Room, Tailwind, boosts, types/forms, status, volatile counters and move
history remain available. Unknown remaining durations use `[null, null]`, and
known absent status uses `[0, 0]`. Standard weather/terrain and screens use
conservative public duration ranges; hidden extender items and internal sleep,
Protect/stall or other private counters are not copied from truth. Relevant
attempts/reveals remain in ordered public events, including effects that do not
have a specialized numeric feature. Typed events are part of the observation
contract, not optional diagnostics; a future tensorizer must preserve these
distinctions and undergo its own leakage checks.

Revealed `moves` records observed uses, with annotations retained in
`move_history`; called/copied moves do not certify an underlying learned slot.
Public level/gender evidence survives later form changes. A `turn` event's stamp
is the newly announced turn, while intervening actions use the current turn.

Champions HP displays floor(percent), with living 1% as a minimum and color
suffixes at 20/50%. Opposing HP stores the observed fraction and conservative
closed outer bounds, including the color's exact threshold where applicable;
true maximum HP is unknown. It is not ordinary Showdown's ceiling-percent model.
Own HP and PP are exact. Previously revealed bench HP is historical evidence,
not a read of current hidden bench truth. Public appearance types come from the
pinned dex, with transformation/type-change events applied afterward.

Snapshots deep-copy every boundary. Native Showdown omits active requests and
may mutate locked/trapping flags while regenerating them in `fromJSON`. The
wrapper passes null tombstones to bypass regeneration and then restores exact
requests. This preserves private corrections, PRNG, queued continuations,
pending choices and knowledge. Trusted snapshots are not actor observations.
Round trips, sibling replays, invalid submissions and policy errors are tested.

## Executable evidence

`config/selfplay/p2.json` binds the clean engine and P1b smoke/training corpora by
hash. `scripts/check_selfplay_reference.py --out tmp/<fresh-directory>` runs the
adversarial fixtures and 16 paired-orientation full games, freezes runtime source,
records every action and both actor-view hashes, saves final states, and emits
throughput, machine and run manifests. `--test-report <passing-junit.xml>` freezes
targeted test evidence as well. `--replay tmp/<run-directory>` verifies bound
artifacts, current runtime source, every transition/event/reward/view hash and
all final truth/knowledge states. Only timestamps are normalized in state hashes.

The diagnostic actor samples uniformly over complete legal joint pairs. It is
neither a trained policy nor a meaningful strength comparison. Throughput includes
Python actor selection, JSON transport, public projection and trace hashing;
inventory/startup, reset validation and final-state transfer are reported apart.
Snapshot microbenchmarks include transport/projection, not just native engine
copy time. Node memory is a post-game sample, not a peak. Sixteen short games
do not characterize training, long-game histories or exhaustive mechanic support.
