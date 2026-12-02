@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_CMD=py"
    ) else (
        where python >nul 2>nul
        if errorlevel 1 (
            echo Python was not found. Install Python and try again.
            pause
            exit /b 1
        )
        set "PYTHON_CMD=python"
    )

    echo Creating the project virtual environment...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 goto :error

    echo Installing project dependencies...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :error
)

echo Starting Market Lens...
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Startup failed. Check the error above and try again.
pause
exit /b 1
