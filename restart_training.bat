@echo off
REM Double-click if training looks stuck: stops it and starts it again from the
REM last finished round.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\restart_training.ps1"
