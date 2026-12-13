@echo off
REM Double-click to stop Windows sleeping for 5 hours (like caffeinate on a Mac).
REM For a different length: keep_awake.bat 8
set HOURS=%1
if "%HOURS%"=="" set HOURS=5
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\keep_awake.ps1" -Hours %HOURS%
