@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" spectrum_analyzer.py
) else (
    py -3 spectrum_analyzer.py
)

endlocal