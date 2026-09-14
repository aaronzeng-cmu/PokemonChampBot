# Marginal selector shadow mode

The sealed holdout was consumed and did not meet the promotion confidence gate.
The deployable marginal selector is therefore available only as a no-tap,
ordinary-move shadow diagnostic. It never changes the action sent to the game.

The selective controller is calibrated only from the 42-family validation
artifact. A controller is not considered supported until it has at least 20
validation overrides across 10 families; below that threshold it remains a
diagnostic-only, fail-closed controller. The calibration report and controller
are [marginal_shadow_gate_calibration.json](../models/experiments/deployable_marginal_selector_v1/marginal_shadow_gate_calibration.json)
and [marginal_shadow_controller_v1.json](../models/experiments/deployable_marginal_selector_v1/marginal_shadow_controller_v1.json).
They are validation diagnostics, not a new holdout or promotion decision.  The
selected rule has enough events for shadow measurement (26 overrides across 16
families), but its family-benefit interval still crosses zero; it is not a
strength/promotion claim.

## Preconditions

**September 8 operator update:** Clams is current again. The supplied screenshots
match its saved moves, items, abilities, and max HP. For automatic selection,
use the command below instead of the dated fixed-Camerupt command. That older
command remains an explicit roster override.

### Automatic saved-team selection: no-tap capture

**Faster capture canary (September 8):** in Command Prompt, run
`scripts\capture_no_tap.cmd` from the repository root. It uses lossless
`adb-gzip`, targets 2 fps, and removes the extra polling delay. Auto-team and the
locked marginal-shadow configuration are preserved. See
[capture measurements and limitations](raw_frame_replay.md) before increasing
the rate. The longer PowerShell command below retains the original PNG backend.

Run from the repository root, before leaving team preview. Allow two complete
preview reads before confirming your selection. This uses the same marginal
shadow diagnostic and never sends input:

```powershell
$captureId = Get-Date -Format 'yyyyMMdd_HHmmss'
conda run --no-capture-output -n PokemonChampBot python -m src.cv_bridge.shadow_loop `
  --format doubles --auto-team --team-manifest teams/live_team_manifest.json `
  --marginal-shadow `
  --marginal-shadow-lock models/experiments/deployable_marginal_selector_v1/candidate_lock.json `
  --marginal-shadow-controller models/experiments/deployable_marginal_selector_v1/marginal_shadow_controller_v1.json `
  --device cuda --max-battles 1 --stability-frames 1 `
  --temporal-control --capture-interval 0.15 --frame-buffer-size 32 `
  --record-frames "logs/cv_bridge/raw_frames/auto_$captureId" `
  --screenshot-dir "logs/cv_bridge/marginal_shadow/auto_$captureId"
```

Look for `[TEAM] auto-detected champions_live_clams`. `--auto-team` works in
ordinary bot execution too; it cannot combine with `--team-id` or `--team`.
It matches all six species against hash-validated entries in the live manifest,
independent of preview row order. Partial/duplicate reads wait; unmatched or
ambiguous rosters block decisions. The saved pool now contains Clams and Camerupt
v3 only, so both rosters match uniquely. Camerupt v1/v2 were removed at the
operator's request. Auto-detection cannot see hidden moves/items from sprites.
The simulator corpus is not used as a source of live profiles.

Raw recordings snapshot the entire candidate pool and journal the selected team
and fingerprint. Replay restores that pool and reruns detection. Start capture
at preview; the bot cannot infer a full team from a mid-battle pair of actives.

### Explicit Camerupt v3 recipe

1. `mb_current_camerupt_room_v3` is the only saved Camerupt version and the
   manifest default: Farigiraf holds Sitrus Berry with Protect in slot 1;
   Kingambit has Low Kick in slot 3. The existing
   `champions_live_clams` entry was reconfirmed on September 8. Register additional current teams with:

   ```powershell
   conda run --no-capture-output -n PokemonChampBot python scripts/register_live_team.py `
     --team-id mb_current_other `
     --profile teams/live_profiles/mb_current_other.json `
     --showdown-export teams/live_profiles/mb_current_other.txt `
     --ack-current
   ```

   The profile must be produced/checked from the current in-game team view; the
   622-team simulator corpus is not sufficient to invent HP or move metadata.
2. Verify the selected manifest entry:

   ```powershell
   conda run --no-capture-output -n PokemonChampBot python scripts/validate_live_team_manifest.py `
     --team-id mb_current_camerupt_room_v3 `
     --require-team-id mb_current_camerupt_room_v3
   ```

## No-tap shadow command

Use the exact recovered V3a checkpoint and finalized candidate lock. The
adapter scores six V3a-ranked legal learner pairs in one batch, logs every
score/margin/latency/legality result, and falls back to V3a on any contract,
candidate, legality, or latency failure. Forced and voluntary switches remain
on V3a.

```powershell
conda run --no-capture-output -n PokemonChampBot python -m src.cv_bridge.shadow_loop `
  --format doubles `
  --team-manifest teams/live_team_manifest.json `
  --team-id mb_current_camerupt_room_v3 `
  --marginal-shadow `
  --marginal-shadow-lock models/experiments/deployable_marginal_selector_v1/candidate_lock.json `
  --marginal-shadow-controller models/experiments/deployable_marginal_selector_v1/marginal_shadow_controller_v1.json `
  --device cuda `
  --max-battles 1 `
  --stability-frames 1 `
  --screenshot-dir logs/cv_bridge/marginal_shadow/mb_current_camerupt_room_v3
```

Leave `--live` absent. This exact roster is also validation family
`worlds26_roster_757854537d`, which participated in controller calibration.
Therefore its live results are useful for operational and decision-quality
review, but they are not an independent model-strength estimate.

For the temporal-control canary, append
`--record-frames logs/cv_bridge/raw_frames/current_v1_canary_01 --temporal-control` to the command
above (choose a new suffix on subsequent runs). This records the actual sampled
pixels and processed frame IDs for offline comparison. See
[raw_frame_replay.md](raw_frame_replay.md) for all/observed/buffered replay,
reconciliation gates, and capture-gap diagnostics. Keep this first run to one
battle with no `--live` flag. The candidate remains unvalidated on a full live battle.

Marginal shadow automatically changes the debounce setting to one stable frame,
even when `--stability-frames 2` is left at its normal default.  This is safe
because the adapter never taps.  A stable `MOVE_SELECTION` is a valid initial
shadow decision when the main command HUD was not sampled; later move lists are
still gated on a post-action transition so the same turn is not recorded twice.
Every new stable `TEAM_PREVIEW` is treated as a battle boundary once prior
decision/turn state exists.  If the preceding `RESULTS` frame was missed, the
old battle is finalized there with its parsed result, or with
`outcome=unknown`/`finalization_status=incomplete_boundary` when no result can
be recovered.  Unknown outcomes are never fabricated as losses, and the
tracker—including team-wide Mega availability, roster memory, decision index,
and event deduplication—is reset before the next preview.

### Manual preview and live-state safeguards

In no-tap mode the preview model only makes a recommendation.  The model state
is not seeded from that recommendation.  During preview the client uses either
the pre-confirmation left-roster layout or the compact `Standing By` layout;
the loop OCRs both badge columns and commits the operator's ordered Bring-4
(Bring-3 in singles) only when one unambiguous layout yields every badge from
`1..N` exactly once.  The first valid permutation is recorded provisionally as
soon as the counter reaches `N/N`, before the operator presses Done.  The loop
continues polling both layouts and reconciles a later complete permutation until
the preview boundary; only then is `team_preview_selection_final` authoritative.
If a later read shows a visible counter or badge change without a complete
permutation, the candidate is marked unresolved and is not finalized. Blank
transition frames with no selection evidence are tolerated, but the model stays
paused until a final authoritative permutation exists.
The recommendation is retained as `model_recommendation` diagnostic metadata.
If the badges cannot be read, the
loop records `manual_preview_unresolved` and pauses model decisions rather than
guessing a roster or corrupting switch masks.  A current team preview should
therefore remain visible while the final selection is made, but it no longer
depends on a post-Done `Standing By` frame.

After a withdrawal, a replacement identity is accepted from an explicit
`sent out` line or two compatible command-HUD reads.  A single changed sprite is
kept provisional, so a missed replacement subtitle does not poison the next
model packet.  During that interval the board validator emits an
`awaiting_replacement` skip and does not create a model packet using the
withdrawn identity.  A replacement outside the finalized brought roster still
fail-closes inference.

After preview changes, run one no-tap battle first and verify a
`team_preview_selection` event plus decision 1 in `shadow_log.jsonl`/the deploy
artifact.  Only after that single-battle check passes should you run the
three-battle integrity canary.  For an existing capture, replay the complete
identity and decision lifecycle (including duplicate re-arms and expert-label
validity) without opening the emulator:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/replay_live_identity_timeline.py `
  --root logs/deploy/live_preview_canary_20260904_v2/session_20260907_155415/battles/battle_001 `
  --output logs/deploy/live_preview_canary_20260904_v2/session_20260907_155415/battles/battle_001/shadow_lifecycle_replay_report_v1.json
```

The replay reports duplicate decision windows, board-identity mismatches, and
exact labels with unresolved targets as review failures.  It does not infer a
loss from a missing outcome.
three-battle integrity canary for Focus Sash, monotonic fainting, and expert
label reconstruction.

The latched Bring-4 is also checked against the first observed send-out and
command-board leads, including their physical order. An unexpected species or
lead-order change records `preview_roster_contradiction` and pauses model
inference; it never silently rewrites the switch roster. If a replacement
changes the active signature before the next command window, the loop records a
`decision_rearmed` event so an exchange that followed a faint is not skipped.

Opponent faint state is monotonic: an empty/noisy HP panel cannot revive a
previously fainted identity.  An explicit send-out, or a strong positive HUD
observation (high-confidence species and HP evidence), is required before a
slot can reopen.  A parsed Focus Sash activation is an explicit survival signal
and protects the survivor from the transient empty bar during the damage
animation; a later explicit faint still wins.  Empty opponent slots are removed
from the active map, so stale identities cannot become legal targets.

Battle-log side flags are reconciled against the closed own/opponent rosters when
the identity is unambiguous. Unknown OCR move IDs are retained as unresolved
audit events and are rejected before they can reveal a move, update a choice
lock, or become an opponent continuation action.

An accepted observed move from our side also updates the same item-gated Choice
lock used for committed commands. This matters in no-tap sessions: after a
manually observed Brave Bird from a Choice Scarf user, the next packet exposes
only that move (or a legal switch). Ditto Transform is recorded as a temporary
`transformed_species` field while retaining Ditto's roster identity. Wide Guard
protection and reordered Focus Sash subtitles are acknowledged, while malformed
item identifiers such as `focussash3` fail closed and cannot mutate the board.

For manually played turns, the event timeline also emits a conservative
`manual_action_label`: `exact`, `partial`, or `censored`.  Only a complete,
target-resolved action without interruptions is `exact`.  Flinches, confusion
self-damage, blocked moves, timeouts, incomplete joint actions, and pre-action
faints are never treated as expert passes.  Use only `exact` rows for expert
matching; review `partial` rows as context and exclude `censored` rows.

A shadow session writes the usual `shadow_log.jsonl` /
`battle_log.jsonl`; each marginal decision includes `shadow_adapter`, readable
move/target names, canonical candidate IDs, selector score, score margin,
latency, and the fallback reason when applicable. Review 5–10 battles across at
least three current teams before considering a separate, human-monitored
one-battle canary. The sealed holdout, PPO, recursive search, and live taps stay
disconnected.

Each decision records both `selected` (the gated action actually returned) and
`ungated_selected` (the raw marginal-model suggestion), including complete
candidate scores and the rejection reason. This makes a shadow session useful
even when the support gate accepts no overrides.

To replay saved timelines without opening the emulator, run the identity audit
after a session:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/replay_live_identity_timeline.py `
  --root logs/deploy/live_preview_canary_20260904_v2 `
  --output logs/deploy/live_preview_canary_20260904_v2/identity_replay_report_v2.json
```

The report separates unresolved/invalid events, side-flag corrections, stale
board identities, and active-fainted ghosts. A `needs_review` battle is not a
model-quality sample until its board identity is repaired or explicitly marked
censored.

Run this command yourself with the emulator/game already open, then stop after
three to five manually played battles. The loop never taps in this mode.
Prioritize roster recognition, both Mega candidates, Trick Room, Choice Scarf
locks, Final Gambit, U-turn, and forced replacements; review every disagreement
in `battle_log.jsonl` before considering any execution canary.

## Causal forks for queued overrides

The network battle protocol cannot expose Showdown's internal
`Battle.toJSON()` object. The canary therefore writes
`override_events.jsonl` as a snapshot-pending queue. To measure an
override causally, capture a raw pinned simulator snapshot at the same
decision boundary and map it to the queue's stable `event_id`:

```json
{
  "battle-gen9championsvgc2026regmb-517193|decision=1|fingerprint=76ef4e57a6edb9c69c11":
    "snapshots/override-0001.json"
}
```

Each snapshot file may be a raw `Battle.toJSON()` object or an envelope:
`{"snapshot": <state>, "source": <model-facing source metadata>}`. When
available, the source envelope should include the exact tokens, both masks,
ordered roster, request/force-switch fields, and feature-contract hashes.
The bridge rejects a stale source hash or simulator build.

Run the snapshot-backed common-random-number replay with:

```powershell
conda run --no-capture-output -n PokemonChampBot python scripts/collect_marginal_override_forks.py `
  --events models/experiments/marginal_simulator_canary_aa_v2/override_events.jsonl `
  --snapshot-map models/experiments/marginal_simulator_canary_aa_v2/override_snapshot_map.json `
  --out models/experiments/marginal_override_forks_v1/forks.jsonl `
  --event-results-out models/experiments/marginal_override_forks_v1/event_results.jsonl `
  --report models/experiments/marginal_override_forks_v1/override_forks_report.json `
  --simulator-root ..\pokemon-showdown `
  --pin config/simulator/pokemon_showdown.json `
  --opponent-policy native_max_damage `
  --agent-continuation-policy native_max_damage `
  --horizon 16 `
  --future-seeds "[1,2,3,4]"
```

The command restores every source, checks clone parity, captures the canonical
raw snapshot, and replays both baseline and selected choices over the same
future seeds. Missing snapshots and invalid choices are reported per event as
`pending`/`failed`; they are never silently converted into zero
returns. `common_seed_fork_ready` is true only when every queued event
completed. This is simulator-only causal evidence and does not authorize live
taps.

## Planned live contract v2

The current V3a live input carries max HP plus species, moves, item, and
ability. It does not expose exact Attack, Defense, or Speed, so the marginal
overlay is not expected to model damage ranges, Trick Room ordering, or
Choice-lock implications perfectly. Do not mutate the locked v1 contract
before shadow review. A future v2 should add observed/base stat fields with
explicit presence masks, update the feature-contract and checkpoint hashes,
re-run packet/legality parity, and compare against v1 on a new MB cohort.
