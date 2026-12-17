# Validate the current private helper build

## Development result and feedback follow-up (2026-10-01)

Bench preview is now available in source only during a confirmed forced-switch
menu, including a pivot move such as Flip Turn. Startup loading, voluntary
switches, and a faint before the replacement menu opens leave it hidden.
Select a Pokémon above **Effective Speed**;
Damage, Speed and Threats use that hypothetical field placement. For two vacant
doubles slots, choose a different Pokémon in each selector. The board labels
selected Pokémon **(preview)**. **Return to observed field** clears the choice;
actual send-out clears it automatically. Comparison uses the current field and
available roster HP/status; entry abilities and hazards are not simulated.
Choices may include saved-team Pokémon not brought when that roster is unknown.

The native UI and engine path were tested locally. Latest log
`20261001_151135_dbcd11ce` covers Flip Turn in both slots and Salamence's KO
replacement; replay checks selector visibility and clearing after send-out.
Add one replacement preview to the short development-PC live recheck: verify
the selected Pokémon's Damage and Speed, reset once, then confirm the controls
clear on the real send-out. No extra clean-PC trip or build is needed yet.

The user completed steps 1–3 below through live battles on the development PC.
Feedback fixes now allow pasting a team while connected, recognize the reviewed
female Indeedee preview tuple, and end a conceded battle only on the completed
result. Restart the source helper and verify these three interactions in a
short development-PC live pass; a new clean-PC trip is not needed for this pass.

Step 4 was checked offline using session `20261001_102701_7e9ff214`. Both battles
are in one journal, since recordings follow reader sessions rather than matches.
Its 240,920-byte `events.jsonl.xz` has 13,956 consecutive rows and a successful
summary. Corrected replay has 285 compact steps and separate preview/start/end
bookmarks for both matches; all 279 steps from the preferred first battle start
produced snapshots with intact integrity. Use **File → Open direct journal…**,
then select that file under the development project's `logs/direct_reader`.
The updated picker starts in this directory. Portable builds instead store
recordings under `%LOCALAPPDATA%\PokemonChampHelper\logs\direct_reader`.
No clean build has been prepared.

## Next validation on the development PC

The requested source feature checklist is implemented. The next live pass should
use `scripts/start_battle_helper_lean.cmd` on the development PC before another
clean-PC trip. The current private ZIP predates the single team-paste flow,
common native form coverage, faster initial scan, and the latest sharing fixes.
Clean-build preparation remains paused at the user's request.

1. Use **Helper → Paste my team…** and import the team being played. Confirm
   the source label is pending until party evidence arrives, then identifies the
   imported team. A partial party fitting two distinct saved rosters should
   remain unresolved.
2. Connect with Champions open, wait for the connected notice, and play two
   consecutive battles. Check that the board resets and the format, common
   reviewed forms, team spreads, and advice update correctly. Check startup
   timing against the local baseline in `battle_helper_performance.md`.
3. Disconnect/reconnect once and launch the same source helper again while it
   is open. Check that advice clears on disconnect, the first window is not
   disturbed, and reconnect follows a fresh session.
4. Close the helper, open its finished journal, and use the battle/message
   navigation. Confirm compact replay and the compressed recording are usable.
   Keep automatic sharing off during this pass; local synthetic Worker upload
   and retry already passed, while deployed-service validation is separate.

The original clean-PC recovery/performance sequence below remains the final
packaged validation pass after a new build is authorized. It was written for the
earlier `compact-replay` baseline.

## Existing clean-PC baseline sequence

Use the already tested `compact-replay` ZIP for this pass. Do not rebuild or
change the helper while collecting results. The clean-PC baseline is one
completed Doubles battle and replay with a 163 KiB finished recording and no
reader errors. This pass checks recovery and whole-session resource use before
deciding which features belong in a clean release build.

## On the other PC

1. Close the helper. Copy [measure_helper_session.ps1](../scripts/measure_helper_session.ps1) to the PC and
   open PowerShell in its folder. Start a 30-minute read-only sample before
   opening the helper:

   ```powershell
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\measure_helper_session.ps1 -DurationSeconds 1800
   ```

   It writes a timestamped CSV in Downloads. It records process names, PIDs,
   CPU time, memory, and the active journal's byte count; it does not read
   battle messages or send anything over the network. Press Ctrl+C if the
   session ends early; the CSV written so far remains usable. The `Discovery`
   column says `helper-only` if Windows denies process-tree inspection; in that
   mode Node is omitted to avoid counting unrelated Node processes.

2. Launch the current helper and connect. Note when the window appears, when
   LDPlayer says connected, and when the first useful advice appears. Wait for
   the connected notice before starting a battle.
3. Play **two consecutive battles without closing the helper**. Confirm the
   board resets between battles, identifies the correct format, and updates
   after a move. Open the finished direct journal and confirm both battles are
   navigable without an integrity warning or thousands of polling steps.
4. While the first helper window is open, launch the same executable again.
   The second launch should not create another working reader or disturb the
   first window. Record the message you see.
5. After a battle, use **Helper → Disconnect owned reader**, then reconnect to
   LDPlayer. The disconnected board must not present stale advice as live.
   Reconnect should reach a fresh connected state. If convenient, also close
   LDPlayer while the helper is idle, reopen Champions, and reconnect; this
   tests unexpected device loss separately from a deliberate disconnect.
6. Close the helper normally. Check that the completed recording has
   `events.jsonl.xz` and `summary.json`, and no large `capture_source.js`.

For the manual update/rollback check, keep this ZIP and the previous private
ZIP in separate extracted folders. With every helper window closed, open the
previous build once, close it, then reopen the current build. Saved teams and
settings should remain available. Do not mix the two `_internal` folders or
delete `%LOCALAPPDATA%\PokemonChampHelper`. If the previous build reports that
it cannot reuse a newer reader, close it and move on; a build mismatch must not
silently attach to a reader from another build.

## Evidence to review

The sampler CSV is in Downloads. The helper also writes
`%LOCALAPPDATA%\PokemonChampHelper\logs\helper-performance.jsonl`, which records
launch, UI shown, reader connected, and periodic analysis timings. These two
files do not contain the battle journal. Share them along with the approximate
start/end times and any error message. If replay or connection fails, also
share the relevant completed recording folder as in the earlier clean-PC tests.

The performance review should report startup stages, analysis timing against
the provisional 250 ms budget, helper/reader/Node CPU and memory, and active
versus compressed journal size. Process metrics cannot measure injected work
inside LDPlayer; any emulator slowdown must be noted separately. There is no
established whole-app CPU target yet, so record a baseline before choosing one.
The latest 13.9-minute clean-PC journal reached 39 MiB before compression and
finished at 163 KiB; this is a single-session disk reference, not a long-run cap.

Stop after these checks and review the wanted feature list before preparing a
clean release build.
