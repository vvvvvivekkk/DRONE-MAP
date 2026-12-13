# One-shot: setup (if needed) -> quick end-to-end check -> full training run.
# Launched by start_training.bat. Every step is logged to logs\*.log.
# Extra arguments are passed to the full run, e.g. --final-imgsz 800 --final-epochs 30
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$PipelineArgs = @())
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

function Test-Cuda {
    & $Venv -c "import sys, torch; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'CUDA OK' if ok else 'NO CUDA', torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)" 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "logs\setup.log" -Append | Out-Host
    return ($LASTEXITCODE -eq 0)
}

# Installs the GPU build of PyTorch that matches this laptop's NVIDIA driver.
# Done LAST and with --no-deps so no other package can swap it for the CPU build.
function Install-CudaTorch {
    $smi = (& nvidia-smi 2>$null | Out-String)
    $drv = 0.0
    if ($smi -match "CUDA Version:\s*(\d+)\.(\d+)") { $drv = [double]("{0}.{1}" -f $Matches[1], $Matches[2]) }
    Log ("NVIDIA driver supports CUDA up to: " + $drv)
    $builds = [ordered]@{ "cu130" = 13.0; "cu129" = 12.9; "cu128" = 12.8; "cu126" = 12.6; "cu124" = 12.4; "cu121" = 12.1; "cu118" = 11.8 }
    foreach ($b in $builds.Keys) {
        if ($drv -gt 0 -and $builds[$b] -gt $drv) { continue }
        Log "Trying PyTorch GPU build $b"
        $rc = Run "setup.log" @($Venv, "-m", "pip", "install", "--upgrade", "--force-reinstall", "--no-deps",
                                "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/$b")
        if ($rc -eq 0 -and (Test-Cuda)) { Log "PyTorch GPU build $b works"; return $true }
    }
    return $false
}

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
    if ((Run "setup.log" @($Venv, "-m", "pip", "install", "-r", "requirements.txt", "onnx", "onnxslim", "onnxruntime-gpu", "scipy", "pytest")) -ne 0) { Log "FAILED: requirements install (see logs\setup.log)"; exit 1 }
}
# Make sure PyTorch can actually use the GPU (repairs a CPU-only install in place).
if (-not (Test-Cuda)) {
    Log "PyTorch cannot see the GPU - installing the matching GPU build"
    if (-not (Install-CudaTorch)) { Log "FAILED: no PyTorch GPU build worked. Update the NVIDIA driver (NVIDIA App > Drivers) and run again."; exit 1 }
}
Run "setup.log" @($Venv, "scripts\check_gpu.py") | Out-Null
Log "Setup OK - training will use the GPU"

# ---------------------------------------------------------------- quick check
if (-not (Test-Path "runs\missions\yolo_quick\mission_log.json")) {
    Log "Quick end-to-end check (~30-45 min)"
    Run "quick.log" @($Venv, "scripts\pipeline.py", "--quick") | Out-Null
    if (-not (Test-Path "runs\missions\yolo_quick\mission_log.json")) { Log "FAILED: quick run did not finish (see logs\quick.log)"; exit 1 }
    Log "Quick check PASSED"
}

# ---------------------------------------------------------------- full run
Log "Full training run (overnight). Safe to stop and restart: finished stages are skipped."
# Remember the options, so a restart (from either .bat) continues the SAME run
# instead of starting a different one from round 1.
$OptFile = "logs\last_options.txt"
if ($PipelineArgs.Count -gt 0) {
    Set-Content -Path $OptFile -Value ($PipelineArgs -join " ")
} elseif (Test-Path $OptFile) {
    $saved = (Get-Content $OptFile -Raw).Trim()
    if ($saved) { $PipelineArgs = $saved -split "\s+"; Log "Continuing with the previous options" }
}
if ($PipelineArgs.Count -gt 0) { Log ("Full-run options: " + ($PipelineArgs -join " ")) }
Run "full.log" (@($Venv, "scripts\pipeline.py") + $PipelineArgs) | Out-Null
if (Test-Path "runs\missions\yolo\mission_log.json") { Log "ALL DONE: runs\missions\yolo\mission.gif" } else { Log "Full run stopped (see logs\full.log). Double-click start_training_fast.bat (or start_training.bat) to continue from the next round." }
