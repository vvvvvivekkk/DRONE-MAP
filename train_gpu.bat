@echo off
REM Runs the full SkyMap training pipeline on the GPU. Safe to re-run: finished
REM stages are skipped. Extra arguments are passed through, e.g.:
REM   train_gpu.bat --quick
REM   train_gpu.bat --from final
cd /d "%~dp0"
if not exist .venv (
  echo Run setup_gpu.bat first.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
python scripts\pipeline.py %*
pause
