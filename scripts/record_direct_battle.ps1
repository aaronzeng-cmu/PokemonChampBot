param(
    [ValidateRange(1, 3600)][int]$Seconds = 1800,
    [string]$Serial = 'emulator-5554',
    [string]$Adb = 'C:/LDPlayer/LDPlayer14/adb.exe',
    [ValidateRange(0.5, 10)][double]$ScreenInterval = 1.0,
    [ValidateRange(64, 20480)][int]$MaxRecordingMB = 4096
)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'capture_direct_text.ps1') -Mode memory-battle -RecordScreens -Seconds $Seconds -Serial $Serial -Adb $Adb -ScreenInterval $ScreenInterval -MaxRecordingMB $MaxRecordingMB
exit $LASTEXITCODE
