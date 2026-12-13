@echo off
REM One-time setup on Windows + NVIDIA GPU (tested target: RTX 4060 laptop).
REM Double-click this file, or run it from a terminal in this folder.
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python not found. Install Python 3.11 from python.org and tick "Add to PATH".
  pause
  exit /b 1
)

if not exist .venv (
  echo Creating virtual environment .venv ...
  python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo Installing PyTorch with CUDA 12.4 ...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 goto :fail

echo Installing project requirements ...
pip install -r requirements.txt
pip install ultralytics onnx onnxslim onnxruntime-gpu opencv-python scipy
if errorlevel 1 goto :fail

python scripts\check_gpu.py
if errorlevel 1 goto :fail

echo.
echo Setup OK. Start training with:   train_gpu.bat
echo (or a quick 30-45 minute test:  train_gpu.bat --quick)
pause
exit /b 0

:fail
echo.
echo Setup failed - scroll up for the first red error message.
pause
exit /b 1
