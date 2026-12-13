@echo off
REM Same as start_training.bat, but the final model trains faster:
REM 800-pixel images and at most 30 rounds (about 6-7 hours instead of ~20).
call "%~dp0start_training.bat" --final-imgsz 800 --final-epochs 30
