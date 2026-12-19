@echo off
REM SkyMap v2: double-click to train and test everything (continues where it stopped).
REM Optional: start_v2.bat --skip-ablations
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_v2.ps1" %*
