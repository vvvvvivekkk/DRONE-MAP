@echo off
REM Double-click to set up (first time) and train SkyMap on the GPU.
REM Progress is written to the logs folder. Safe to close and re-open: it resumes.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\train_all.ps1" %*
echo.
echo Finished - see logs\status.log
pause
