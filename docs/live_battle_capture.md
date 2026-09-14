# Live Battle Capture Guide

Use this runbook to collect 5–10 fresh Pokémon Champions battles for OCR,
state-tracking, and policy diagnosis. Regulation MC is the active format.

> **Operator ownership:** only the human operator starts a Champions live or
> shadow run. Coding agents may prepare the command, verify prerequisites, and
> inspect the resulting session after the operator says it has finished, but
> must not launch the capture process or send matchmaking/navigation taps. This
> prevents two bridge processes from controlling the same physical battle.

## Before starting

1. Start LDPlayer and Pokémon Champions.
2. Use **1920×1080 landscape**. The current regions and tap coordinates are
   calibrated for that display size.
3. Open the ranked-battle area in Champions.
4. Open a PowerShell terminal and prepare the project environment:

```powershell
conda activate PokemonChampBot
Set-Location C:\Projects\Fun\PokemonChampBot
```

The bridge auto-detects LDPlayer's ADB installation and normally connects to
`127.0.0.1:5555`. If startup repeatedly reports that it cannot capture a frame,
confirm that LDPlayer's local ADB/debugging option is enabled and restart the
emulator.

### Team identity contract

Every live/shadow invocation resolves the own roster from
`teams/live_team_manifest.json` and the selected `--team-id` (default
`mb_current_camerupt_room_v1`). The manifest pins both the JSON profile used by the CV
tracker and the MB Showdown export, including SHA-256 hashes and the six species
and move lists. A complete contradictory team-preview or active-species read
records `team_contract_mismatch` and fail-closes the session before another
policy decision or tap. The current perception path has no independent move-list
OCR; when that evidence is added, use the same contract validator.

`teams/champions_live_team.json` remains a dated execution-regression mirror,
not an implicit model or promotion roster. The current profile/export are
`teams/live_profiles/mb_current_camerupt_room_v1.{json,txt}`. The v2/v3 profiles remain
available for historical replay. If another profile
is needed, add a new manifest entry and select it explicitly with `--team-id`.

## Recommended: capture while playing manually

This is the safest full validation mode. It observes the game, records model
inputs and dry-run decisions, but never taps the emulator. You play the battles
yourself.

```powershell
python -m src.cv_bridge.shadow_loop `
  --format doubles `
  --team-manifest teams/live_team_manifest.json `
  --team-id mb_current_camerupt_room_v1 `
  --model-path models/bc_transformer_latest.pt `
  --preview-model-path models/preview_model.pt `
  --deploy `
  --poll 0.15 `
  --screenshot-interval 1.0 `
  --screenshot-keep 0
```

Start matchmaking and play 5–10 complete battles. After the final results
screen has been recognized and the terminal prints `[RESULTS]`, press
**Ctrl+C** in the terminal.

`--screenshot-keep 0` prevents pruning during this dedicated capture. It can
use substantial disk space, so the resulting `logs/deploy/` data should not be
committed to git.

For an OCR-only capture, add `--no-policy` and omit both model-path arguments.
That lighter mode does not produce per-decision `model_context.jsonl` records.

## One-battle bounded-search comparison

After the V4 offline search gate, use this separate dry-run to compare the V6
PPO baseline with the one-ply live-state suggestion. It observes and logs only;
you still select every action in Champions.

```powershell
python -m src.cv_bridge.shadow_loop `
  --format doubles `
  --team-manifest teams/live_team_manifest.json `
  --team-id champions_live_clams `
  --model-path models/league/promoted/reg_mb_v2b_league_06_live_canary.zip `
  --preview-model-path models/preview_model.pt `
  --shadow-lookahead `
  --stability-frames 1 `
  --deploy `
  --poll 0.15 `
  --screenshot-interval 1.0 `
  --screenshot-keep 0
```

Do **not** add `--live`; the CLI rejects that combination. At every command
screen, wait for `[LOOKAHEAD]` to print before choosing your actions so the
observer cannot miss a short manual decision window. Play one complete battle
manually. After `[RESULTS]` appears, press Ctrl+C and run:

```powershell
python scripts/summarize_live_search_shadow.py
```

The shadow loop may print a dry-run replacement suggestion, but it never taps,
consumes the live retry budget, or records that suggestion as the human's actual
switch. If you enter Fight before it samples the main command HUD, it can capture
the new comparison from MOVE_SELECTION after a real prior-turn battle event.

The summary lists each changed decision in readable form and checks capture
coverage (at least one decision per two applied allied move events, with no more
than two allied moves between adjacent decisions), adapter errors, same-turn
re-decisions before any move/switch/send-out/faint, baseline ranking mismatches,
estimator identity, mean/max latency, and the suggestion no-progress streak. The
counter follows search suggestions over the real observed states; it does not
assume that the human actually chose the suggested action.

## One-battle staged-V6 control verification

Use this short autonomous run after a live control-path correction. It enables
taps for staged V6 but keeps bounded search disabled. Monitor the emulator and
stop with Ctrl+C if a party selection repeats or targets a grey row.

```powershell
python -m src.cv_bridge.shadow_loop `
  --format doubles --live `
  --team-manifest teams/live_team_manifest.json `
  --team-id champions_live_clams `
  --model-path models/league/promoted/reg_mb_v2b_league_06_live_canary.zip `
  --preview-model-path models/preview_model.pt `
  --deploy --max-battles 1 --poll 0.15
```

This is not a search live-tap canary. A valid verification has the exact staged
V6 hash, no unbrought species in model-context `brought`, no grey-row party tap,
no unresolved same-turn re-decision, and no input timeout.

## One-battle bounded-search live-tap canary

Only use this after the staged-V6 control verification passes. This is the first
mode in which bounded search may change a real Champions action, so watch the
emulator and be ready to press Ctrl+C. Coding agents must not start it.

```powershell
python -m src.cv_bridge.shadow_loop `
  --format doubles --live `
  --team-manifest teams/live_team_manifest.json `
  --team-id champions_live_clams `
  --model-path models/league/promoted/reg_mb_v2b_league_06_live_canary.zip `
  --preview-model-path models/preview_model.pt `
  --live-lookahead-canary `
  --deploy --max-battles 1 --poll 0.15 `
  --screenshot-interval 1.0 --screenshot-keep 0
```

The command refuses to start if the checkpoint hash, team, legacy preview path,
authoritative Regulation M-C dex cache, one-battle bound, or logging/live flags
differ. Search may execute at most two changed actions over at most 20 decisions.
The V2 estimator applies type effectiveness and fails closed when the baseline
matchup cannot be resolved. A result over 150 ms, illegal pair,
adapter/ranking/estimator fault, control recovery, or timeout permanently falls
back to ordinary V6 for the rest of the battle. The terminal prints
`[LIVE_LOOKAHEAD] FALLBACK` when that happens.

After the battle finishes and the process exits, run:

```powershell
python scripts/summarize_live_search_canary.py
```

The audit requires one completed battle, stable brought-four state, the exact V6
hash, no recovery/timeout/hard fallback, selected actions matching the executed
indices, latency within bounds, and one or two actual search overrides. Zero
overrides is safe but does not exercise search taps, so it reports REVIEW.

## Three-battle bounded-search validation

Use this only after a V2 one-battle canary has passed both the mechanical audit
and human review. The human operator starts it; coding agents must not launch it.

```powershell
python -m src.cv_bridge.shadow_loop `
  --format doubles --live `
  --team-manifest teams/live_team_manifest.json `
  --team-id champions_live_clams `
  --model-path models/league/promoted/reg_mb_v2b_league_06_live_canary.zip `
  --preview-model-path models/preview_model.pt `
  --live-lookahead-validation `
  --deploy --max-battles 3 --poll 0.15 `
  --screenshot-interval 1.0 --screenshot-keep 0
```

Each battle receives a fresh limit of two overrides, 20 decisions, and 150 ms
per decision. Exhausting an override or decision budget falls back to V6 only
for that battle and resets for the next one. A hard fault—illegal output,
latency, adapter/ranking/estimator error, control recovery, or input timeout—
latches baseline-only V6 for the remainder of all three battles. Stop with
Ctrl+C if you see repeated party selection, a grey row, or other unsafe input.

After all three battles finish and PowerShell returns, run:

```powershell
python scripts/summarize_live_search_validation.py
```

The mechanical gate requires exactly three completed, operationally clean
battles, exact V6/team/legacy-preview/Regulation-MC contracts, search overrides
in at least two battles, and two to six total overrides. Win/loss record is
reported but is not a three-game quality gate. Review every changed action
against its screenshot and subsequent battle events before treating the result
as promotion evidence.

## Alternative: autonomous live capture

This mode lets the current BC policy choose actions and enables emulator taps.
Review the emulator during the run and be ready to stop it with **Ctrl+C**.

```powershell
python -m src.cv_bridge.shadow_loop `
  --format doubles --live `
  --team-manifest teams/live_team_manifest.json `
  --team-id mb_current_camerupt_room_v3 `
  --model-path models/bc_transformer_latest.pt `
  --preview-model-path models/preview_model.pt `
  --deploy `
  --max-battles 5 `
  --poll 0.15 `
  --screenshot-interval 1.0 `
  --screenshot-keep 0
```

Change `--max-battles 5` to `10` for a ten-battle run. After the final battle,
the bot should choose **Quit Battling** and stop automatically.

## What to watch during a run

The terminal should report:

- the BC and preview models loaded;
- the EasyOCR device and species recognizer;
- a new `[DEPLOY] session -> ...` path;
- detected UI states, battle-log events, board summaries, and decisions;
- `[RECOVER]` lines only when the UI still needs an input or retry;
- one `[RESULTS]` line at the end of each battle.

Press **`c` while the terminal is focused** to save an extra manual snapshot
when you notice any of these:

- battle text was read incorrectly or missed;
- the wrong active Pokémon or side was identified;
- weather, status, boosts, items, abilities, or switching state is wrong;
- the bot waits, passes, chooses an illegal action, or targets incorrectly;
- Champions says **“the server did not receive your input”**;
- the UI state changes but the terminal appears stuck on the old state.

Manual captures are never auto-pruned and include a JSON sidecar containing the
current perception result.

Rank-up rewards are handled automatically: when the `Rank-Up Reward` modal
appears after a win, the live bot recognizes its title and presses **Close**
before processing the normal results screen. If it ever remains open, press
`c` first so the modal and its exact layout are retained for review.

## Local-model setting for this capture

Do **not** add `--local-event-model`, `--local-event-vision`, or
`--local-event-apply` to the live capture command. The current local-model
fallback averages several seconds per unresolved line and would distort frame
timing. It is intended for offline/shadow experiments after capture.

## Where the capture is stored

Every `--deploy` run creates:

```text
logs/deploy/session_YYYYMMDD_HHMMSS/
├── session.json
├── session_summary.json
├── session_issues.jsonl                 # only when issues are recorded
└── battles/
    ├── battle_001/
    │   ├── battle_meta.json
    │   ├── battle_log.jsonl
    │   ├── model_context.jsonl
    │   ├── issues.jsonl / issues_summary.json  # optional
    │   └── screenshots/
    │       └── manual/                  # only after pressing c
    └── battle_002/ ...
```

Find the newest session in PowerShell:

```powershell
Get-ChildItem logs\deploy -Directory |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 1 FullName, LastWriteTime
```

`battle_log.jsonl` is the authoritative timeline, not just an OCR transcript.
The most useful `kind` values for control-path review are:

- `decision`: final action indices/readable action, planned taps, exact taps sent,
  policy time, and total submission time;
- `decision.shadow_lookahead`: PPO baseline and search suggestion (indices plus
  readable text), activation reason, proxy estimator, progress streak, and
  reranker latency when `--shadow-lookahead` is enabled;
- `recovery`: move, target, or full-turn retry with attempt number, duration, and
  exact taps sent;
- `force_switch`: selected party row and exact select/confirm taps;
- `control_notice`: a true input timeout reported by Champions;
- `automatic_struggle`: the normal “no moves left” fallback, which is not an
  input timeout.

Every sent tap includes its label, `(x, y)` coordinate, and UTC timestamp. This
means a missed input can be diagnosed even if the sampled screenshot record did
not happen to capture the decision frame.

## Quick completion check

Before considering the run complete, confirm:

- there is one `battle_###` folder per completed battle;
- each battle contains a non-empty `battle_log.jsonl` file;
- `model_context.jsonl` is non-empty when the policy was enabled (the
  recommended and autonomous commands);
- screenshots cover team preview, several turns, replacements, and results;
- any problem you noticed has a nearby manual capture or automatic screenshot;
- `session_summary.json` reports the expected number of completed battles.

For the next autonomous validation set, the acceptance gates are:

- `input_timeouts` is `0` in every `battle_meta.json`;
- “no moves left” followed by Struggle appears as `automatic_struggle`, not
  `control_notice`;
- no target tap uses an empty opponent slot;
- a row-4 forced replacement completes without exhausting recovery attempts.
- `force_switch_timeout` does not appear in a `control_notice`, and no replacement
  prompt reaches three unconfirmed submission cycles;
- after Parting Shot, its replacement prompt does not select the outgoing pivot;
- if a commanded switch is followed by the partner fainting, the replacement
  prompt does not select the Pokémon that was just switched in;
- no force-switch row is retried after Champions says that Pokémon is already
  battling.
- a living sole survivor never receives or selects `pass`; its empty partner is
  the only slot allowed to pass;
- Taunt blocked by Protect causes at most one final victim-resolution wait before
  the bot proceeds with the next command screen.

Because the project workspace is shared with Codex, no archive is necessary.
After the run, ask: **“Inspect the newest deploy session and compare the OCR,
tracker state, masks, and screenshots.”**

To rebuild the policy-quality review corpus and audit after a run:

```bash
conda activate PokemonChampBot
python -m scripts.build_live_decision_review
```

This writes `data/cv/live_decision_review.jsonl` and
`docs/live_decision_audit.md`. New captures preserve the exact observation
tensor and both legal-action masks in `model_context.jsonl`, so a reviewed row
with `corrected_actions` can be used directly by a future hard-example training
step. Older captures remain useful for human review but are not bit-for-bit
train-ready.

If two bridge processes accidentally control or record the same physical
battle, keep the raw evidence but add each contaminated
`session_name/battle_name` to `data/cv/live_decision_exclusions.jsonl`. The
review builder then omits it from policy, outcome, and control summaries without
destroying the diagnostic capture.

## Reference result: 2026-08-20 capture

The first full pass using this runbook produced two useful baselines:

- `session_20260820_231732`: five autonomous battles, 3 wins / 2 losses and
  37 policy decisions;
- `session_20260820_235817`: one OCR-only dry-run battle, completed normally.

All 37 autonomous model contexts had the expected `39×25` observation shape.
No action slot had an empty legal mask, no active species was duplicated, and
the forced-switch and one-Pokémon endgame masks matched the screenshots.

Review of the battle text led to deterministic fixes for:

- spaced possessives and reordered subtitle chunks;
- switch-out followed by single-Pokémon send-out;
- side-less faint messages when the species identity is unique;
- noisy ability-popup prefixes;
- Tailwind/screens, weather ending, sleep confirmation and Competitive boosts;
- Knock Off item removal without leaking the outgoing Pokémon's identity-bound
  moves, ability or item into the replacement slot;
- common informational messages that should be acknowledged without mutating
  state.

After those fixes, replaying 246 distinct messages from both sessions leaves
only seven win/loss banners unparsed. Those banners are intentionally handled
by the separate battle-outcome recorder and no longer count as live OCR issues.
The historical `session_issues.jsonl` files remain unchanged because they record
what the code observed during the original run.

The next useful capture is another five autonomous battles using the command
above. Its purpose is to validate the fixes online, especially an opponent
switch, Tailwind/screen activation, Knock Off, and a forced replacement. A local
LLM is still not recommended in the synchronous live path; these captures did
not expose a remaining stateful event that required one.

## Reference result: 2026-08-21 disabled-move run

`session_20260821_133846` completed five autonomous battles at 4 wins / 1 loss
and exposed Disable/Choice-lock handling, automatic Struggle, and empty-opponent
targeting. Those mechanics are now represented in the action mask and target
planner. The following observability pass added authoritative decision, retry,
force-switch, timeout, and automatic-Struggle records described above. The full
offline suite after that pass is 370 passed and 2 skipped.

## Reference result: 2026-08-21 five-battle control validation

`session_20260821_155358` completed five autonomous battles at 2 wins / 3 losses
with 63 policy decisions. The previous control gates passed: zero true input
timeouts, no target taps on an empty foe slot, a successful party-row 4
replacement, and one normal automatic Struggle classified separately from a
timeout.

The remaining long waits were party-selection stalls rather than server input
timeouts. Captured screenshots showed Champions rejecting an already-battling
Pokémon four times in a row. Two stale-state windows caused this: Parting Shot's
outgoing user had already been removed from the tracked board even though it
could not replace itself, and a newly commanded switch-in was not yet visible on
an authoritative command screen when its partner fainted. The tracker now keeps
those Pokémon temporarily unavailable to the party picker until the next command
HUD confirms the board.

The same capture added deterministic parsing for noisy send-out lines, “come
back,” Encore ending, and White Herb restoring lowered stats. Eleven of its 17
historical issue lines now parse; the other six are partial or heavily garbled.
The next capture should specifically exercise Parting Shot and the
switch-then-partner-faint sequence while retaining the earlier acceptance gates.

## Reference result: 2026-08-21 sole-survivor run

`session_20260821_182110` completed five autonomous battles at 3 wins / 2 losses
with 52 policy decisions. It had zero true input timeouts, no retries of an
already-battling party member, no empty-foe target taps, and successful row-3 and
row-4 replacements.

The main issue appeared late in battle 4 after only Milotic remained. Its mask
contained ten legal moves but also exposed the internal pass token, which the BC
model preferred for five consecutive re-decisions. Because Champions has no pass
command for a living Pokémon, those choices sent no taps and consumed roughly 30
seconds of move time. Normal-turn masks now reserve pass for an empty or fainted
partner only; every living active must move or switch.

Battle 5 also showed the opponent's Taunt fail into Protect without a victim
subtitle. The bridge reread the same command HUD six times waiting for a line
that could no longer appear. That fallback is now limited to one final read.
Replay recognizes 9 of the 12 captured OCR issue lines, including Focus Sash
consumption and Reflect ending; the three remaining lines are incomplete or
heavily garbled. The next run should validate immediate sole-survivor action and
the shorter Taunt fallback while retaining all earlier control gates.
