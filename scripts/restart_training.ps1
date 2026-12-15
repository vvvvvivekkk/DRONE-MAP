# Stops a stuck/frozen SkyMap training run and starts it again.
# The new run continues from the last finished round (nothing is lost).
$Root = Split-Path -Parent $PSScriptRoot
$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    $_.CommandLine -like "*scripts\pipeline.py*" -or $_.CommandLine -like "*training/train.py*" -or $_.CommandLine -like "*training\train.py*" }
if ($procs) {
    foreach ($p in $procs) { & taskkill /PID $p.ProcessId /T /F | Out-Null }
    Write-Host "Stopped the old training run. Waiting for the GPU to free up..." -ForegroundColor Yellow
    Start-Sleep -Seconds 15
} else {
    Write-Host "No training was running."
}
Write-Host "Starting training again (continues from the last finished round)..." -ForegroundColor Green
Start-Process -FilePath (Join-Path $Root "start_training_fast.bat") -WorkingDirectory $Root
Start-Sleep -Seconds 3
