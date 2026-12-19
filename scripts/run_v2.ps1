# Launched by start_v2.bat. Runs scripts/pipeline_v2.py in the project's Python
# environment, logs everything to logs\v2.log, and remembers extra options so a
# restart continues the same run.
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$PipelineArgs = @())
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force -Path logs | Out-Null
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$Venv = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Venv)) { Write-Host "No .venv found - run start_training.bat once first (it sets up Python)." -ForegroundColor Red; Read-Host "Press Enter"; exit 1 }
$Opt = Join-Path $Root "logs\v2_options.txt"
if ($PipelineArgs.Count -gt 0) { Set-Content $Opt ($PipelineArgs -join " ") }
elseif (Test-Path $Opt) { $PipelineArgs = (Get-Content $Opt -Raw).Trim() -split "\s+" | Where-Object { $_ } }
$Host.UI.RawUI.WindowTitle = "SkyMap v2 training - leave open"
Write-Host "SkyMap v2: real drone data, fair scores, comparison table, tracking, speed, 20-city flights." -ForegroundColor Cyan
Write-Host "It continues where it stopped if you close this window and start it again." -ForegroundColor Cyan
& $Venv -m pip install -q motmetrics gdown 2>&1 | Out-Null
& $Venv scripts\pipeline_v2.py @PipelineArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath logs\v2.log -Append
Write-Host "`nFinished (or stopped). Results: runs\v2\report.md" -ForegroundColor Green
Read-Host "Press Enter to close"
