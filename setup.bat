@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  ADALM Pluto SDR - dependency setup
echo ============================================
echo.

set "LIBIIO_DIR=%~dp0lib\libiio"
set "LIBIIO_ZIP=%TEMP%\libiio-windows.zip"
set "LIBIIO_EXTRACT=%TEMP%\libiio-win"

if exist "%LIBIIO_DIR%\libiio.dll" (
    echo libiio already present at %LIBIIO_DIR%
    goto :python_deps
)

echo Downloading libiio Windows binaries...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://github.com/analogdevicesinc/libiio/releases/download/v0.26/Windows.zip' -OutFile '%LIBIIO_ZIP%' -UseBasicParsing"
if errorlevel 1 (
    echo Failed to download libiio. Install manually from:
    echo https://github.com/analogdevicesinc/libiio/releases/latest
    goto :end
)

echo Extracting libiio...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -Path '%LIBIIO_ZIP%' -DestinationPath '%LIBIIO_EXTRACT%' -Force"
if errorlevel 1 goto :end

if not exist "%LIBIIO_DIR%" mkdir "%LIBIIO_DIR%"

for /r "%LIBIIO_EXTRACT%\Windows-VS-2022-x64" %%F in (*.dll) do (
    copy /Y "%%F" "%LIBIIO_DIR%\" >nul
)
if exist "%LIBIIO_DIR%\libiio.dll" goto :copied_dll

for /r "%LIBIIO_EXTRACT%" %%F in (libiio.dll) do (
    copy /Y "%%F" "%LIBIIO_DIR%\" >nul
    goto :copied_dll
)

echo libiio.dll not found in downloaded archive.
goto :end

:copied_dll
echo libiio installed to %LIBIIO_DIR%

:python_deps
echo.
echo Installing Python packages...
if exist ".venv\Scripts\pip.exe" (
    ".venv\Scripts\pip.exe" install -U pylibiio pyadi-iio numpy scipy pyqtgraph PyQt6 kagglehub pillow scikit-learn joblib
) else (
    py -3 -m pip install -U pylibiio pyadi-iio numpy scipy pyqtgraph PyQt6 kagglehub pillow scikit-learn joblib
)

echo.
echo If Pluto is connected over USB, also install the USB drivers:
echo https://github.com/analogdevicesinc/plutosdr-m2k-drivers-win/releases/latest
echo.
echo Setup complete. Run run.bat to launch the spectrum analyzer.

:end
endlocal
