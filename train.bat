@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" train_signal_model.py
) else (
    py -3 train_signal_model.py
)

endlocal