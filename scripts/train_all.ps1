# One-shot: setup (if needed) -> quick end-to-end check -> full training run.
# Launched by start_training.bat. Every step is logged to logs\*.log.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force -Path logs | Out-Null
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

function Log($msg) { $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg; Write-Host $line -ForegroundColor Cyan; Add-Content logs\status.log $line }

function Run($logName, [string[]]$cmd) {
    Log ("RUN " + ($cmd -join " "))
    & $cmd[0] $cmd[1..($cmd.Length - 1)] 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "logs\$logName" -Append | Out-Host
    return $LASTEXITCODE
}

$Venv = Join-Path $Root ".venv\Scripts\python.exe"

# ---------------------------------------------------------------- setup
if (-not (Test-Path $Venv)) {
    Log "Setting up Python environment (first run only, ~10-15 min: PyTorch is ~2.5 GB)"
    $base = $null
    foreach ($v in @("3.11", "3.12", "3.10")) {
        try { & py "-$v" -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $base = @("py", "-$v"); break } } catch {}
    }
    if (-not $base) {
        try { & python -c "import sys; assert sys.version_info >= (3,9)" 2>$null; if ($LASTEXITCODE -eq 0) { $base = @("python") } } catch {}
    }
    if (-not $base) { Log "FAILED: no Python 3.10-3.12 found. Install Python 3.11 from python.org (tick 'Add to PATH') and run again."; exit 1 }
    Log ("Using Python: " + ($base -join " "))
    if ($base.Length -gt 1) { & $base[0] $base[1] -m venv .venv } else { & $base[0] -m venv .venv }
    if (-not (Test-Path $Venv)) { Log "FAILED: could not create .venv"; exit 1 }
    Run "setup.log" @($Venv, "-m", "pip", "install", "--upgrade", "pip") | Out-Null
    if ((Run "setup.log" @($Venv, "-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu124")) -ne 0) { Log "FAILED: PyTorch install (see logs\setup.log)"; exit 1 }
    if ((Run "setup.log" @($Venv, "-m", "pip", "install", "-r", "requirements.txt", "onnx", "onnxslim", "onnxruntime-gpu", "scipy", "pytest")) -ne 0) { Log "FAILED: requirements install (see logs\setup.log)"; exit 1 }
}
if ((Run "setup.log" @($Venv, "scripts\check_gpu.py")) -ne 0) { Log "FAILED: GPU not usable from PyTorch (see logs\setup.log)"; exit 1 }
Log "Setup OK"

# ---------------------------------------------------------------- quick check
if (-not (Test-Path "runs\missions\yolo_quick\mission_log.json")) {
    Log "Quick end-to-end check (~30-45 min)"
    Run "quick.log" @($Venv, "scripts\pipeline.py", "--quick") | Out-Null
    if (-not (Test-Path "runs\missions\yolo_quick\mission_log.json")) { Log "FAILED: quick run did not finish (see logs\quick.log)"; exit 1 }
    Log "Quick check PASSED"
}

# ---------------------------------------------------------------- full run
Log "Full training run (overnight). Safe to stop and restart: finished stages are skipped."
Run "full.log" @($Venv, "scripts\pipeline.py") | Out-Null
if (Test-Path "runs\missions\yolo\mission_log.json") { Log "ALL DONE: runs\missions\yolo\mission.gif" } else { Log "Full run stopped early (see logs\full.log). Double-click start_training.bat to resume." }
