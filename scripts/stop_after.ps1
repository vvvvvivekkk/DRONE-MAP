# Stops the SkyMap training after N hours (default 3), cleanly at the end of a
# training round, so nothing is lost. Start it again later with
# start_training_fast.bat and it continues from the next round.
param([double]$Hours = 3, [string]$Run = "auto")

$Root = Split-Path -Parent $PSScriptRoot
function RunDir {
    if ($Run -ne "auto") { return (Join-Path $Root "runs\dronemap\$Run") }
    $c = Get-ChildItem (Join-Path $Root "runs\dronemap\*\results.csv") -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($c) { return $c.Directory.FullName } else { return (Join-Path $Root "runs\dronemap\final") }
}
$RunDir = RunDir
$Csv = Join-Path $RunDir "results.csv"
$Last = Join-Path $RunDir "weights\last.pt"
$Deadline = (Get-Date).AddHours($Hours)
$Round = [TimeSpan]::FromMinutes(23)   # first guess; replaced by the measured round time
$Host.UI.RawUI.WindowTitle = "Stop training at about $($Deadline.ToString('HH:mm'))"

function Rounds { $script:RunDir = RunDir; $script:Csv = Join-Path $script:RunDir "results.csv"; $script:Last = Join-Path $script:RunDir "weights\last.pt"; if (Test-Path $Csv) { [Math]::Max(0, (Get-Content $Csv | Measure-Object -Line).Lines - 1) } else { 0 } }

function Stop-Training {
    # Wait until the checkpoint of the round that just finished is written.
    $t0 = Get-Date
    while ((Test-Path $Last) -and (Test-Path $Csv) -and ((Get-Item $Last).LastWriteTime -lt (Get-Item $Csv).LastWriteTime) -and ((Get-Date) - $t0).TotalSeconds -lt 180) {
        Start-Sleep -Seconds 5
    }
    Start-Sleep -Seconds 10
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*scripts\pipeline.py*" -or $_.CommandLine -like "*pipeline_v2.py*" -or $_.CommandLine -like "*eval_*.py*" -or $_.CommandLine -like "*benchmark_speed.py*" -or $_.CommandLine -like "*training/train.py*" -or $_.CommandLine -like "*training\train.py*" }
    foreach ($p in $procs) { & taskkill /PID $p.ProcessId /T /F | Out-Null }
    Write-Host "`nTraining stopped after round $(Rounds). Double-click start_v2.bat (or start_training_fast.bat for the old run) to continue later." -ForegroundColor Green
}

Write-Host "Training will stop at the end of the last round that fits before $($Deadline.ToString('HH:mm'))." -ForegroundColor Cyan
Write-Host "Leave this window open. Close it to cancel the automatic stop."
$seen = Rounds
$seenAt = $null
while ($true) {
    Start-Sleep -Seconds 20
    $n = Rounds
    if ($n -gt $seen) {
        $now = Get-Date
        if ($seenAt) { $Round = $now - $seenAt }   # measured length of one round
        $seen = $n; $seenAt = $now
        Write-Host ("  round {0} finished at {1}  (one round = {2:N0} min)" -f $n, $now.ToString("HH:mm"), $Round.TotalMinutes)
        if ($now + $Round -gt $Deadline) { Stop-Training; break }
    }
    if ((Get-Date) -gt $Deadline.AddMinutes(40)) { Stop-Training; break }   # safety net
}
Read-Host "Press Enter to close"
