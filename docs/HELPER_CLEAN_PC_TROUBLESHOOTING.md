# Clean-PC troubleshooting

Use this when [setup](HELPER_CLEAN_PC_SETUP.md) does not resolve a connection problem. Open PowerShell on the test PC. Enter commands without the `PS>` prompt text.

## Package self-check

From the extracted `PokemonChampHelper` folder:

```powershell
.\PokemonChampHelper.exe --self-check "$env:TEMP\champion-helper-check.json"
Get-Content -LiteralPath "$env:TEMP\champion-helper-check.json"
```

`"ok": true` confirms bundled resources loaded. It does not test live attachment.

## ADB and game checks

Use the `adb.exe` path selected in **Helper → Emulator settings…**. This example uses a `D:` installation:

```powershell
$adb = 'D:\LDPlayer\LDPlayer14\adb.exe'
& $adb devices
& $adb -s emulator-5554 shell su -c id
& $adb -s emulator-5554 shell pidof jp.pokemon.pokemonchampions
```

Replace `emulator-5554` with the serial printed by `adb devices` if yours differs. It should show `device`, `uid=0(root)`, and a numeric game process ID. The helper detects the instance automatically during normal use.

## Newest reader failure

```powershell
$logs = Join-Path $env:LOCALAPPDATA 'PokemonChampHelper\logs\direct_reader'
$session = Get-ChildItem -LiteralPath $logs -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
"Session: $($session.Name)"
$summaryPath = Join-Path $session.FullName 'summary.json'
Get-Content -LiteralPath $summaryPath -Raw | ConvertFrom-Json | Select-Object ready, failed, exit_code, counts
```

During a live connection, event rows are in `events.jsonl`. After the reader stops, the lean journal may be compressed to `events.jsonl.xz`. This command reads either form and prints only failure rows:

```powershell
$plain = Join-Path $session.FullName 'events.jsonl'
$archive = Join-Path $session.FullName 'events.jsonl.xz'
if (Test-Path -LiteralPath $plain) {
    $lines = Get-Content -LiteralPath $plain -Tail 300
} elseif (Test-Path -LiteralPath $archive) {
    # The helper can replay this archive directly; share summary.json for initial diagnosis.
    $lines = @()
} else {
    $lines = @()
}
$lines | ForEach-Object { try { $_ | ConvertFrom-Json -ErrorAction Stop } catch { $null } } |
    Where-Object { $_.kind -in @('detached','host_error','agent_error','error','storage_limit','overflow','sequence_gap') } |
    Select-Object kind, @{Name='message';Expression={$_.payload.message}}, @{Name='reason';Expression={$_.payload.reason}}
```

If the archive exists, use **File → Open direct journal…** in the helper to replay it, or provide only `summary.json` and the exact on-screen error for initial diagnosis. Avoid posting the complete journal, team export, or screenshots publicly.
