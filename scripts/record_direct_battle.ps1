param(
    [ValidateRange(1, 3600)][int]$Seconds = 1800,
    [string]$Serial = 'emulator-5554',
    [string]$Adb = 'C:/LDPlayer/LDPlayer14/adb.exe',
    [ValidateRange(0.5, 10)][double]$ScreenInterval = 1.0,
    [ValidateRange(64, 20480)][int]$MaxRecordingMB = 4096,
    [ValidateSet('unknown', 'singles', 'doubles')][string]$RecordedFormat = 'unknown',
    [switch]$RecordScreens,
    [switch]$RawJournal,
    [switch]$PreviewIdentities,
    [switch]$Hidden
)
$ErrorActionPreference = 'Stop'
# Memory journal is compacted to observations plus battle.pcb.jsonl.gz and battle.txt by default.
# Pass -RecordScreens or -RawJournal only when a full Frida graph dump is required.
$capture = Join-Path $PSScriptRoot 'capture_direct_text.ps1'
$readerArgs = @{
    Mode = 'memory-battle'
    Seconds = $Seconds
    Serial = $Serial
    Adb = $Adb
    ScreenInterval = $ScreenInterval
    MaxRecordingMB = $MaxRecordingMB
    RecordedFormat = $RecordedFormat
}
if ($RecordScreens) {
    $readerArgs.RecordScreens = $true
}
if ($RawJournal) {
    $readerArgs.RawJournal = $true
}
if ($PreviewIdentities) {
    $readerArgs.PreviewIdentities = $true
}
if ($Hidden) {
    $readerArgs.Hidden = $true
}
& $capture @readerArgs
exit $LASTEXITCODE
