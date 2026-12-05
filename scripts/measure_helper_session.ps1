# Read-only CPU, memory, and active-journal sampling for a private helper test.
# Run this before launching the helper to include startup. Ctrl+C keeps the CSV.
param(
    [ValidateRange(1, 14400)][int]$DurationSeconds = 1800,
    [ValidateRange(1, 60)][int]$IntervalSeconds = 5,
    [string]$OutputPath = ''
)

$ErrorActionPreference = 'Stop'
if (-not $OutputPath) {
    $name = 'helper-process-samples-{0}.csv' -f (Get-Date -Format 'yyyyMMdd_HHmmss')
    $OutputPath = Join-Path (Join-Path $env:USERPROFILE 'Downloads') $name
}
$OutputPath = [IO.Path]::GetFullPath($OutputPath)
if (Test-Path -LiteralPath $OutputPath) {
    throw "Output already exists: $OutputPath"
}
$outputDirectory = [IO.Path]::GetDirectoryName($OutputPath)
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null

$journalRoot = Join-Path $env:LOCALAPPDATA 'PokemonChampHelper\logs\direct_reader'
$started = Get-Date
$sample = 0
Write-Host "Sampling helper processes for up to $DurationSeconds seconds. Output: $OutputPath"

while (((Get-Date) - $started).TotalSeconds -lt $DurationSeconds) {
    $sample++
    $nowUtc = [DateTime]::UtcNow.ToString('o')
    $journalBytes = 0L
    $session = ''
    if (Test-Path -LiteralPath $journalRoot) {
        $recent = Get-ChildItem -LiteralPath $journalRoot -Directory |
            Sort-Object LastWriteTime -Descending | Select-Object -First 5
        foreach ($folder in $recent) {
            $journal = Join-Path $folder.FullName 'events.jsonl'
            if (Test-Path -LiteralPath $journal) {
                $journalBytes = (Get-Item -LiteralPath $journal).Length
                $session = $folder.Name
                break
            }
        }
    }

    $discoveryMode = 'process-tree'
    try {
        $processes = @(Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId, Name)
    } catch {
        # Some Windows accounts deny CIM enumeration. Still measure the two
        # helper executables by name; leave Node out rather than count an
        # unrelated node.exe process.
        $discoveryMode = 'helper-only'
        $processes = @(Get-Process -Name 'PokemonChampHelper' -ErrorAction SilentlyContinue |
            ForEach-Object {
                [pscustomobject]@{
                    ProcessId = $_.Id
                    ParentProcessId = 0
                    Name = 'PokemonChampHelper.exe'
                }
            })
    }
    $byPid = @{}
    $helperPids = @{}
    foreach ($process in $processes) {
        $id = [int]$process.ProcessId
        $byPid[$id] = $process
        if ($process.Name -ieq 'PokemonChampHelper.exe') {
            $helperPids[$id] = $true
        }
    }

    $rows = @()
    foreach ($process in $processes) {
        if ($process.Name -ine 'PokemonChampHelper.exe' -and $process.Name -ine 'node.exe') {
            continue
        }
        $ancestor = [int]$process.ProcessId
        $seen = @{}
        $owned = $false
        for ($depth = 0; $depth -lt 12; $depth++) {
            if ($helperPids.ContainsKey($ancestor)) {
                $owned = $true
                break
            }
            if (-not $byPid.ContainsKey($ancestor) -or $seen.ContainsKey($ancestor)) {
                break
            }
            $seen[$ancestor] = $true
            $ancestor = [int]$byPid[$ancestor].ParentProcessId
        }
        if (-not $owned) { continue }
        $runtime = Get-Process -Id $process.ProcessId -ErrorAction SilentlyContinue
        if (-not $runtime) { continue }
        $rows += [pscustomobject]@{
            UtcTime = $nowUtc
            Sample = $sample
            Process = $process.Name
            Discovery = $discoveryMode
            Pid = $process.ProcessId
            ParentPid = $process.ParentProcessId
            CpuTotalSeconds = [math]::Round([double]$runtime.CPU, 3)
            WorkingSetMiB = [math]::Round($runtime.WorkingSet64 / 1MB, 2)
            PrivateMiB = [math]::Round($runtime.PrivateMemorySize64 / 1MB, 2)
            ActiveJournalBytes = $journalBytes
            Session = $session
        }
    }
    if ($rows.Count -eq 0) {
        $rows = @([pscustomobject]@{
            UtcTime = $nowUtc
            Sample = $sample
            Process = ''
            Discovery = $discoveryMode
            Pid = ''
            ParentPid = ''
            CpuTotalSeconds = ''
            WorkingSetMiB = ''
            PrivateMiB = ''
            ActiveJournalBytes = $journalBytes
            Session = $session
        })
    }
    $rows | Export-Csv -LiteralPath $OutputPath -NoTypeInformation -Append -Encoding UTF8
    Start-Sleep -Seconds $IntervalSeconds
}
Write-Host "Saved $sample samples to $OutputPath"
