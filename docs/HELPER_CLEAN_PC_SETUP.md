# Set up Champion Helper on another Windows PC

This guide covers the current Windows ZIP test build. Get the ZIP from the project owner; a public download is not available yet.

## Before you start

You need Windows, LDPlayer with Pokémon Champions installed, your Champions team export, and the complete `PokemonChampHelper-*-windows-x64.zip`. An internet connection lets the helper fetch current ranked usage data.

## 1. Unzip and launch

Right-click the ZIP and choose **Extract All**. Open the extracted `PokemonChampHelper` folder and run `PokemonChampHelper.exe`. Keep the executable and `_internal` folder together. There is no separate Python, Node, or conda installation.

Windows may show **Unknown publisher** for this unsigned test build. Check that you received the ZIP from the project owner before choosing to run it. If the app does not open, note the exact Windows message.

## 2. Prepare LDPlayer

In the LDPlayer instance you will use, open **Settings → Other settings**. Scroll down if you do not see the following options. Turn on **Root permission** and set **ADB debugging** to **Open local connection**. Save and restart LDPlayer. Open Pokémon Champions in that instance before connecting the helper.

## 3. Import your team and connect

The first-run setup window appears automatically. You can reopen it with **Helper → Setup…**.

1. Click **Paste my team…**, paste the full Champions export, and click **Import team**. The helper detects Singles or Doubles during battle and matches your observed party to a saved roster. A new import waits for party evidence before supplying spreads; ambiguous matches stay unresolved.
   Use **Helper → Saved teams…** later to review, replace, or remove the current import or a format-specific team. The existing `compact-replay` ZIP still has separate **Paste Singles team…** and **Paste Doubles team…** buttons; the single paste flow is in source and will be included in the next build.
2. Click **Connect to LDPlayer** while Champions is open. The helper searches common LDPlayer installation locations, including drives other than `C:`, and selects the connected instance where the game is running. The first connection may take a few minutes while it scans the game. **Wait until the LDPlayer notice says connected before starting a battle**; a battle that ends during the initial scan cannot be replayed.
3. If it cannot find `adb.exe`, open **Helper → Emulator settings…**, click **Browse for adb.exe…**, and select the file in your LDPlayer installation (for example, `D:\LDPlayer\LDPlayer14\adb.exe`). You do not need to enter an emulator serial.

Watch the LDPlayer status notice at the bottom of the window. If the helper disconnects, try **Helper → Connect to LDPlayer** again after checking that the game is still open. A saved team is reused on later launches.

The updated source has **Helper → Language / 语言** with **English**, **简体中文**,
**繁體中文**, **日本語**, **Français**, **Deutsch**, **Italiano**, **Español (España)**,
**한국어**, and **Español (Latinoamérica)**.
Choose the language used by your game; this switches the UI and game-text
detection together and saves the choice. This feature is awaiting a new ZIP
and live-game wording checks for the added languages; see [helper languages](HELPER_LANGUAGES.md).

## 4. Check that it works

In a live battle, confirm that the helper identifies Singles or Doubles, fills in the board, and updates advice after a move. Test a second battle and relaunch the helper once. Usage estimates may fill in after the first battle; **Helper → Data and sharing status** shows cache coverage. **Helper → Use metadata offline** stops new metadata requests.

Recordings and settings are saved under `%LOCALAPPDATA%\PokemonChampHelper`. Finished lean recordings use `events.jsonl.xz`; the journal is still available for replay through **File → Open direct journal…**. The temporary live journal may be larger until the reader stops. Preview screenshots are no longer stored in lean sessions.
Replay steps follow battle changes and messages, so repeated background polling does not create thousands of steps in the viewer.

Battle-log sharing is optional and off by default. In the current test ZIP, uploads and Bug Report sending are unavailable without a configured service.

## If something goes wrong

- **Cannot find ADB:** Check **Helper → Emulator settings…** and browse to LDPlayer's `adb.exe`.
- **No game instance found:** Open Champions in LDPlayer, check Root permission and local ADB debugging, restart LDPlayer, then reconnect.
- **Scan timed out:** Leave Champions open, close other heavy programs, and reconnect. If it repeats, note the game and LDPlayer versions.
- **Low disk space:** Recordings normally use the `C:` drive even if LDPlayer or the ZIP is on `D:`. Free space on the drive holding `%LOCALAPPDATA%\PokemonChampHelper`, then reconnect.
- **Wrong team:** In the updated source helper, paste the team while connected; the helper matches it on the next update. The older ZIP still requires disconnecting before import. If a partial party matches multiple saved rosters, wait for more party evidence; the helper leaves the selection unresolved.

For the read-only diagnostic commands and package self-check, see [Clean-PC troubleshooting](HELPER_CLEAN_PC_TROUBLESHOOTING.md). When updating, close the helper and extract the new ZIP into a new folder; your saved data stays under `%LOCALAPPDATA%\PokemonChampHelper`.
