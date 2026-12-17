# Portable helper (private alpha)

For first-time Windows setup, see `HELPER_CLEAN_PC_SETUP.md` in this folder.

Extract the entire ZIP and open PokemonChampHelper.exe. Keep its `_internal`
folder alongside it. No Python, conda, or Node installation is required.
LDPlayer and a supported game installation are still required for live use.

On first launch, the setup dialog appears even if a team was saved by an older
helper build. It guides you through pasting your Champions
team, checking LDPlayer settings, and connecting. The source helper now has one
**Paste my team…** action. New imports are available for Singles and Doubles;
the verified battle format and observed party select a saved roster. Before
party evidence arrives, a new import stays pending. Partial parties matching
multiple distinct rosters remain unresolved. The existing `compact-replay` ZIP
still has separate format import buttons until the next build is prepared. You can
reopen it through Helper → Setup. Copy the team export and paste it directly;
no TXT file is needed. The importer treats a valid Champions export's `EVs:`
numbers as Champions stat points and rejects invalid spreads before replacing
the saved team. Enable root/ADB in LDPlayer and open the game. Use Helper →
Emulator settings to choose LDPlayer's adb.exe if it is not found automatically,
then choose Connect to LDPlayer. The reader component is provisioned
automatically. The helper remains passive and sends no game input.
The helper detects the connected LDPlayer instance where Champions is open.
Wait for the LDPlayer notice to say connected before starting a battle; the
initial game-memory scan can take over a minute on an older PC.
Use Helper → Saved teams to review, replace, or remove the current shared import
and per-format team pastes. Replaced imports remain in shared team history.
The updated source allows pasting while connected and re-matches on the next
update. The older ZIP's import action still requires disconnecting.
The updated source also offers **Bench preview** above Effective Speed during
a confirmed forced-switch menu (after a faint or a pivot such as Flip Turn).
Initial field loading and voluntary switch menus leave it hidden. Choose a saved bench
Pokémon to compare Damage, Speed and Threats, then return to the observed field.
The preview clears on actual send-out. It uses current conditions and available
roster HP/status; entry abilities/hazards are not simulated, and brought-roster
availability may be unknown. This feature will be included in the next build.
After a team is saved, later launches try to reconnect automatically and show
retry status while LDPlayer is unavailable. Disconnect owned reader stops
retries for that run.
The status bar keeps an LDPlayer notice visible while connecting, waiting to
retry, connected, failed, or disconnected. Choosing Connect from the Helper
menu during an attempt explains that it is already in progress.
Click a numeric damage cell to see which terrain was included in that
calculation. A Pokémon's changed type and item can still affect damage after
terrain ends.

During battle, the Mega scenario selectors under Effective Speed switch the
calculations between the current form and eligible Mega forms. They update
Speed, Damage, and Threats together. Dashed Speed icons show hypothetical
forms; an observed Mega stays in its observed form. These selections do not
send input to the game.

The executable uses the lean profile. The existing standard/OCR launchers remain
available in the source project and share the same underlying code. Their optional
diagnostic/training dependencies are not included in this lean ZIP. The live
reader observes only guarded public opponent preview identities and resolves
forms through a build-bound, screenshot-reviewed table. A tuple absent from
that table stays unresolved; later public battle evidence still takes precedence.
The helper does not capture a screenshot for form matching, run text OCR, or
bundle the icon matcher. The previous private-alpha ZIP still uses its older
icon-matching path until a new build is prepared.
Use Disconnect owned reader to stop a reader this window started. Closing the
window also requests its reader to stop. A helper-owned reader checks its parent
process and exits if the helper closes unexpectedly. If that reader ends while
the window stays open, the helper starts a replacement and follows its new
session. A shared reader remains under its original owner's control.

Settings, team imports, metadata cache, and logs live under
%LOCALAPPDATA%/PokemonChampHelper, outside the extracted application. To update,
close the helper and its reader and extract the whole replacement ZIP into a new
folder. Keep the previous folder for rollback. Do not mix `_internal` folders.
Helper → Clean up old finished recordings offers a 30-day/1 GiB cleanup policy,
keeping the newest two finished recordings and all active sessions. Cleanup is
explicit; no existing logs are deleted merely by opening the app.
The active reader writes a plain journal for live follow. When a helper-owned
session finishes, it compresses that journal to `events.jsonl.xz`; the helper
can open the archive for replay and optional log sharing. Disk use while the
connection is active can be higher than the final archive size.
Lean sessions do not duplicate the bundled capture script in every recording.
Direct-journal replay shows state changes and parsed battle messages as steps,
while retaining the compressed low-level journal for diagnostics.

Live desktop use fetches ranked Singles and Doubles usage/spreads directly from
Pokémon Champions Battle Data over HTTPS. Opening, imports, replay, and self-checks
do not wait for the network. The first live session refreshes only relevant
species in the background; a cold cache may have no usage priors for a species.
New results apply at the next battle, so an active battle's estimates stay fixed.
Helper → Use metadata offline disables direct requests and persists across
restarts; `--offline` does so for that launch. Cached records are fresh for
24 hours and available offline for up to 14 days, with a 32 MiB cache cap.
Helper → Data and sharing status shows per-format coverage, ages, pending
updates, source attribution, and the separate optional upload destination.

Log sharing is off by default. Check “Automatically share parsed battle logs”
to upload a small excerpt from newly completed compact recordings to the
configured HTTPS service.
The first-run setup offers the same optional consent checkbox when an upload
server is configured. If no server is configured, the checkbox is disabled and
the setup dialog explains why.
The app checks while open and on its next launch; it never waits for an upload
while closing. Older completed recordings stay local. A local receipt ledger
prevents acknowledged recordings from being sent again; failures retry later.
Unchecking stops new uploads. An already-sent request cannot be recalled.

Before sending, export keeps only battle subtitles recognized by the existing
parser and pairs each redacted human-readable message with a candidate
machine-readable protocol line when available. The line is a parser
interpretation, not an authoritative game-state record. The complete PCB
archive, full transcript,
unparsed captions, structural observations, scripts, screenshots, device IDs,
host timestamps, and device manifest stay local. Known names and common
contact/path identifiers are redacted; unrecognized names and battle/team
choices can still identify a match. Uploads are not anonymous. Each finished
recording sends at most 8 KiB compressed and 256 pairs, with a flag if entries
were omitted. A recording without parsed messages is skipped locally.

The **Bug Report** tab lets you describe a problem and press **Send bug
report**. Only the text you enter is sent; no log, screenshot, or diagnostics
are attached. Sending is unavailable until an HTTPS service is configured.

A staging website and upload service exist. The battle-log route is disabled
for public use, and the release build's server URL remains blank. Metadata
needs no first-party server. For the service contract and network details, see
docs/HELPER_HOSTED_API.md in the source project. Live reader behavior on a clean
machine recovery/performance checks and public redistribution/licensing remain
release gates. One clean-PC live battle and replay passed with the private
`compact-replay` build; see [the remaining validation checks](HELPER_PRIVATE_ALPHA_VALIDATION.md).

For an offline packaged self-check, run:

    PokemonChampHelper.exe --self-check C:\path\to\writable\check.json

This checks the bundled simulator, example analysis, data, observer hash,
Frida Python dependency, and reviewed native preview resources without contacting a server
or attaching to LDPlayer.
