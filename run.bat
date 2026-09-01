@echo off
setlocal
cd /d "%~dp0"

REM Prefer bundled libiio, then common Analog Devices install locations.
if exist "%~dp0lib\libiio\libiio.dll" (
    set "PATH=%~dp0lib\libiio;%PATH%"
)
if exist "C:\Program Files\Analog Devices\iio\libiio.dll" (
    set "PATH=C:\Program Files\Analog Devices\iio;%PATH%"
)
if exist "C:\Program Files\Analog Devices\IIOLibrary\libiio.dll" (
    set "PATH=C:\Program Files\Analog Devices\IIOLibrary;%PATH%"
)

if not exist "%~dp0lib\libiio\libiio.dll" (
    if not exist "C:\Program Files\Analog Devices\iio\libiio.dll" (
        echo libiio not found. Running setup.bat first...
        call "%~dp0setup.bat"
        if exist "%~dp0lib\libiio\libiio.dll" (
            set "PATH=%~dp0lib\libiio;%PATH%"
        )
    )
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" spectrum_analyzer.py
) else (
    py -3 spectrum_analyzer.py
)

endlocal
