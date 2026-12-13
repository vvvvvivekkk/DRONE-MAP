@echo off
REM Double-click AFTER training has started: it stops training cleanly after
REM about 3 hours (at the end of a round). For another length: stop_after_3h.bat 5
set HOURS=%1
if "%HOURS%"=="" set HOURS=3
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\stop_after.ps1" -Hours %HOURS%
