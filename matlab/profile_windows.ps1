# Optional Windows-only GPU measurement. Use when the card is available.
# From repository root: pwsh -File matlab/profile_windows.ps1
# No service, persistent preference, device reset or remote connection.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$folder = Join-Path $root 'local/compute'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$exe = (Get-Command matlab.exe).Source
$category = [System.Diagnostics.PerformanceCounterCategory]::new('GPU Process Memory')
$active = Join-Path $folder 'active.txt'
Set-Content -LiteralPath $active -Value '0 0'
$client = Start-Process -FilePath $exe -ArgumentList @('-wait','-batch','"addpath(''matlab''); profile_scale()"') -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $folder 'scale.log') -RedirectStandardError (Join-Path $folder 'scale.err') -PassThru
$series = [Collections.Generic.List[string]]::new()
$series.Add('case_id,elapsed_ms,matlab_bytes,system_bytes')
$clock = [Diagnostics.Stopwatch]::StartNew()
$missed = 0
while (-not $client.HasExited) {
    try {
        $fields = [IO.File]::ReadAllText($active).Trim().Split(' ')
        if ($fields.Count -eq 2 -and [int]$fields[0] -gt 0) {
            $used = 0L
            $total = 0L
            $key = 'pid_' + $fields[0] + '_'
            foreach ($counter in $category.ReadCategory()['Dedicated Usage'].Values) {
                $total += $counter.RawValue
                if ($counter.InstanceName.StartsWith($key)) { $used += $counter.RawValue }
            }
            $series.Add(('{0},{1},{2},{3}' -f $fields[1],$clock.ElapsedMilliseconds,$used,$total))
        }
    } catch { $missed += 1 }
    Start-Sleep -Milliseconds 65
    $client.Refresh()
}
$series | Set-Content -LiteralPath (Join-Path $folder 'wddm.csv')
if ($client.ExitCode -ne 0) { throw 'MATLAB failed. Check local/compute/scale.err.' }
$timing = Import-Csv (Join-Path $folder 'scale.csv')
if ($timing.Count -ne 6 -or -not (Select-String -Path (Join-Path $folder 'scale.log') -SimpleMatch 'Completed 6 / 6 cases.')) {
    throw 'Only part of the scan completed. Inspect the log before using the results.'
}
$readings = Import-Csv (Join-Path $folder 'wddm.csv')
$result = foreach ($row in $timing) {
    $points = @($readings | Where-Object { $_.case_id -eq $row.case_id })
    $peak = ($points | Measure-Object matlab_bytes -Maximum).Maximum
    if ($peak -le 0) { throw 'Missing Windows GPU process counters.' }
    $row | Add-Member -NotePropertyName wddm_samples -NotePropertyValue $points.Count
    $row | Add-Member -NotePropertyName matlab_max_MiB -NotePropertyValue ([math]::Round($peak/1MB,2))
    $row
}
$result | Export-Csv -Path (Join-Path $folder 'gpu_scale.csv') -NoTypeInformation
Write-Output "Skipped counter samples: $missed. Results in local/compute/gpu_scale.csv."
