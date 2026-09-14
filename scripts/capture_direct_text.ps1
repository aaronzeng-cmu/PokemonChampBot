param(
    [ValidateRange(1, 3600)][int]$Seconds = 900,
    [string]$Serial = 'emulator-5554',
    [ValidateSet('memory-ui', 'memory-signals', 'memory-hud', 'memory-battle')][string]$Mode = 'memory-ui',
    [switch]$RecordScreens,
    [string]$Adb = 'C:/LDPlayer/LDPlayer14/adb.exe',
    [ValidateRange(0.5, 10)][double]$ScreenInterval = 1.0,
    [ValidateRange(64, 20480)][int]$MaxRecordingMB = 4096
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe'
$toolDir = Join-Path $projectRoot 'tmp/direct_reader'
$serverName = 'pokemonchampbot-frida-server-17.17.0'
$remoteServer = "/data/local/tmp/$serverName"
$localServer = Join-Path $toolDir 'frida-server-17.17.0-android-x86_64'
$expectedHash = 'b34a33bdbcd2f737ef59811ca57a4c2675a528b7ffae71acd4c35337d3cb93f5'
$ownedPid = $null
$probeExit = 1
Push-Location $projectRoot
try {
    if ((Get-FileHash -LiteralPath $localServer -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) {
        throw 'Missing or unverified tooling; run scripts/setup_direct_reader.ps1 first'
    }
    $rootIdentity = & $adb -s $Serial shell 'su -c id'
    if ($LASTEXITCODE -ne 0 -or $rootIdentity -notmatch 'uid=0\(root\)') { throw 'Enable root permission in LDPlayer first' }
    $gamePid = & $adb -s $Serial shell pidof jp.pokemon.pokemonchampions
    if ($LASTEXITCODE -ne 0 -or $gamePid -notmatch '^\d+$') { throw 'Open Champions manually before starting this observer' }
    & $adb -s $Serial pull /storage/emulated/0/Android/data/jp.pokemon.pokemonchampions/files/il2cpp/Metadata/global-metadata.dat (Join-Path $toolDir 'global-metadata.dat')
    if ($LASTEXITCODE -ne 0) { throw 'Could not read installed game metadata' }
    $existingPid = & $adb -s $Serial shell pidof $serverName
    if (-not $existingPid) {
        & $adb -s $Serial push $localServer $remoteServer
        if ($LASTEXITCODE -ne 0) { throw 'Frida server upload failed' }
        & $adb -s $Serial shell chmod 755 $remoteServer
        if ($LASTEXITCODE -ne 0) { throw 'Could not mark the observer executable' }
        $serverResult = & $python scripts/direct_reader_server.py --adb $adb --serial $Serial
        if ($LASTEXITCODE -ne 0) { throw 'Frida server startup failed' }
        $ownedPid = [string](($serverResult | ConvertFrom-Json).pid)
        if ($ownedPid -notmatch '^\d+$') { throw 'Could not identify the observer server process' }
    }
    Write-Output 'Observation only: no taps or matchmaking. UI text is not authoritative battle state.'
    Write-Output 'Wait for discovery (usually several seconds), then perform the agreed manual test.'
    $readerArgs = @('-m', 'src.cv_bridge.direct_reader', '--adb', $Adb, '--serial', $Serial, '--mode', $Mode, '--seconds', $Seconds,
        '--screen-interval', $ScreenInterval.ToString([System.Globalization.CultureInfo]::InvariantCulture), '--max-recording-mb', $MaxRecordingMB)
    if ($Mode -eq 'memory-battle') { $readerArgs += @('--max-events', '100000') }
    if ($RecordScreens) { $readerArgs += '--record-screens' }
    & $python @readerArgs
    $probeExit = $LASTEXITCODE
} finally {
    if ($ownedPid -match '^\d+$') {
        # Recheck identity before stopping only the server this wrapper started.
        $currentPid = (& $adb -s $Serial shell pidof $serverName)
        if ($currentPid -eq $ownedPid) { & $adb -s $Serial shell "su -c 'kill $ownedPid'" }
    }
    Pop-Location
}
exit $probeExit
