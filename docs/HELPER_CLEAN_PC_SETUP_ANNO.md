# Set up Champion Helper on another Windows PC

**Current availability:** This is a private-alpha test guide. Get the ZIP and
its matching `.zip.sha256` file directly from the project owner. There is no
public download yet. The same steps can serve as a public setup guide after the
release and redistribution review; update the example ZIP name and checksum
for that release before publishing.

*Obviously we don't need this part for public release, also you can drop the sha256 part as it creates more problem than it solves for less tech savy people*

## What you need

- A Windows PC that can run LDPlayer and a supported Pokémon Champions
  installation inside LDPlayer.
- The complete `PokemonChampHelper-*-windows-x64.zip` and matching
  `.zip.sha256` file. Copy both files together; do not copy the developer's
  source checkout, settings, teams, or recordings.
- Your own Champions Singles or Doubles team export, ready to paste.
- An internet connection if you want current ranked usage metadata. The helper
  can run without it, but a new installation has no cached usage records.

The portable ZIP contains the helper's Python and Node runtimes. You do not
need to install Python, conda, Node, the simulator checkout, or the source
project. The helper reads the game and provides advice; it does not choose or
execute moves. *You can also remove this part. In general, don't leave anything too defensive for a public release*

## 1. Check and extract the ZIP

Put the ZIP and its `.sha256` file in the same folder. In File Explorer, open
that folder, click the address bar, type `powershell`, and press Enter. Run the
following, replacing the ZIP name with the one you received:

```powershell
$zip = Join-Path (Get-Location) 'PokemonChampHelper-0.1.0a1-windows-x64.zip'
$expected = ((Get-Content -LiteralPath ($zip + '.sha256') -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
if ($actual -ine $expected) { throw 'ZIP checksum does not match; do not use this copy.' }
'Checksum OK'
``` *regular unzip will do*

The current private-alpha ZIP has SHA-256
`8fe1a25c48c33eb3484a233fc85fb0791e4148b1f775122ee25bab900e4926ea`.
If either check disagrees, request a fresh copy of both files.

Extract the **whole** ZIP into a new folder, such as
`C:\Apps\ChampionHelper-alpha`. It creates a `PokemonChampHelper` folder
containing `PokemonChampHelper.exe` and `_internal`. Keep those together. Do
not run the executable from inside the ZIP or mix files from two releases.

If Windows displays an unfamiliar security warning, record its exact text and
confirm the ZIP came from the project owner before proceeding. Do not change
system security settings just to make the test pass. *Again remove this too defensive part for release*

## 2. Prepare LDPlayer

Install or open LDPlayer from its [official site](https://www.ldplayer.net/)
and install Pokémon Champions through your normal game-installation route.
For this clean-PC test, use the same LDPlayer version as the working PC if
possible; that makes packaging problems easier to distinguish from emulator
version differences. In the LDPlayer instance you will use, open **Settings
→ Other settings**, enable **Root permission**, and set **ADB debugging** to
**Open local connection**. Save the settings and restart the emulator. These
labels are from [LDPlayer's own support instructions](https://www.ldplayer.net/support/how-to-solve-locked-screen.html);
they may vary by LDPlayer version. Use a local ADB connection, not the remote
connection option. (*Add a scroll down if needed instruction here as it need scrolling down in my test case which can be hard to find*)

Open the game in that same instance. If you have several LDPlayer instances,
note which one has the game open. The helper needs the path to that LDPlayer
installation's `adb.exe` and the instance's ADB serial; neither is necessarily
the same as on the development PC. (*Add a prompt for this if not found in default location*)

## 3. Launch and connect the helper

Open `PokemonChampHelper\PokemonChampHelper.exe` in the extracted folder. The
first-run setup dialog should appear. If you close it, use **Helper → Setup…**
to reopen it. (*This gives me a windows block unknown publisher prompt so we can note that. But I do not think there is a good way to avoid that?*)

1. Click **Paste Singles team…** or **Paste Doubles team…**. Paste the full
   Champions export and choose **Import team**. The dialog validates the
   Champions stat-point limits before saving. You can later use the matching
   **Helper → Paste my … team…** menu action to replace a team while disconnected. (*For future sake, we should just use paste team without distinguish the two and let helper figure this out in preview/battle*) (*Also we need to add a menu to manage saved teams if we have not already*)
2. Open **Emulator settings…**. Select the actual `adb.exe` under your LDPlayer
   installation and the serial for the instance you are using. The suggested
   path and `emulator-5554` serial are defaults, not guarantees. (*The adb part is fine, but I think the emulator serial part is confusing. Can we automate the detection of this part? As I think a regular user will not be able to check it*) (*It gave me an error: cannot found location of adb. I resolved this by changing to the same path but in D drive, let us see if we can automatically check for those before hand as well*)
3. Choose **Connect to LDPlayer**. Watch the LDPlayer notice at the bottom of
   the helper window. Connection happens in the background and may initially
   say it is waiting or retrying. You can also connect through the **Helper**
   menu after leaving setup. (*Give prompt that they should do it with Champions open on LDPlayer*)

The helper saves teams, settings, metadata cache, and recordings under
`%LOCALAPPDATA%\PokemonChampHelper`, outside the extracted ZIP. A later launch
with a saved team tries to reconnect automatically. You can use **Helper →
Disconnect owned reader** to stop a connection started by this window.

*For future case, try to make the error message more helpful(like the storage issue we encountered before)*
*Also see if you can speed up the connecting process, current one is really slow on my old pc*

## 4. Check a live session

Start with the game open and a team imported. Verify that the connection notice
becomes connected, the helper identifies the battle format, and its advice
updates during a live battle. If possible, test a second battle after the first
and then close and reopen the helper to check automatic reconnection. The
helper may show limited opponent usage estimates during a first battle while
its per-user metadata cache fills; new data applies from the next battle.

Open **Helper → Data and sharing status** to see Singles/Doubles cache coverage,
source age, and whether metadata requests are pending. **Helper → Use metadata
offline** stops direct requests and keeps the setting for later launches.
Ranked usage data comes directly from
[Pokémon Champions Battle Data](https://championsbattledata.com/); the helper
keeps a bounded local cache. Metadata does not pass through the project's
Cloudflare service.

For this private ZIP, optional battle-log sharing is unavailable because no
upload server is configured. It is off by default. The Bug Report tab also
cannot send until a server is configured. Your local battle recordings are not
uploaded during this test.

## Optional offline package check

You can check the bundled resources without connecting to LDPlayer. Open
PowerShell in the extracted `PokemonChampHelper` folder and run:

```powershell
.\PokemonChampHelper.exe --self-check "$env:TEMP\champion-helper-check.json"
Get-Content -LiteralPath "$env:TEMP\champion-helper-check.json"
```

The JSON should say `"ok": true`. This verifies the bundled simulator,
example analysis, observer file, and icon index. It does **not** verify live
game attachment. If the command fails, keep the resulting JSON and note any
Windows message; avoid sharing private battle recordings.

## If something does not work

- **The executable is missing files or will not start:** Confirm the entire
  ZIP was extracted and `_internal` is beside the executable. Recheck the ZIP
  hash. Report any Windows security warning rather than silently bypassing it.
- **No LDPlayer connection:** Confirm the game is open in the configured
  instance, Root permission and local ADB debugging are enabled, LDPlayer was
  restarted after the change, and **Emulator settings…** points to an existing
  `adb.exe`. If needed, run `& 'C:\path\to\LDPlayer\adb.exe' devices` in
  PowerShell to see the available serials. Select the one for your instance.
- **No team or wrong format:** Disconnect, paste the corresponding Singles or
  Doubles Champions export, then reconnect. Do not copy team files from the
  development PC.
- **No usage estimates yet:** Check **Data and sharing status**, confirm
  **Use metadata offline** is unchecked, and allow a later battle to use newly
  fetched records. Core calculations still run without usage metadata.
- **Connection lost:** Check the LDPlayer notice. Reopen the game or emulator;
  the helper can retry. Use **Disconnect owned reader** if you want it to stop
  retrying during this run.

To update, close the helper and its reader, then extract the replacement ZIP
into a **new** folder. Keep the old application folder until the new build
passes your checks. User data under `%LOCALAPPDATA%\PokemonChampHelper` is
separate from both folders. Do not delete that data to update the app.

## What to report after the clean-PC test

Please record the Windows and LDPlayer versions, whether Python/Node/source
files were absent, the ZIP name and checksum result, the game build shown,
whether first-run setup and team import worked, the connection status, whether
a full battle and second launch worked, and any exact error message. A simple
pass/fail note for each is enough. If a recording exists, its folder path and
size can help diagnose storage use; do not send its contents, your team export,
or account details unless you intentionally choose to share them.

*Otherwise looked good, but the current recording size is still too large. Please work on it to remove unnessary part for public version. The goal is less than 1MB per battle at least*