@echo off
rem PriceLab one-command start (Windows).
rem   1. create .venv if it is missing      2. install the pinned Python packages when they change
rem   3. build the frontend if needed       4. serve everything at http://localhost:8000 and open it
rem Use "start.bat --rebuild" to force a fresh frontend build.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [PriceLab] Creating the Python virtual environment...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv || goto :fail
)
set "PY=.venv\Scripts\python.exe"

fc /b backend\requirements.txt .venv\requirements.stamp >nul 2>&1
if errorlevel 1 (
    echo [PriceLab] Installing Python packages, this takes a few minutes the first time...
    "%PY%" -m pip --version >nul 2>&1 || "%PY%" -m ensurepip -q || goto :fail
    "%PY%" -m pip install --disable-pip-version-check -q -r backend\requirements.txt || goto :fail
    copy /y backend\requirements.txt .venv\requirements.stamp >nul
)

set "REBUILD=0"
if /i "%~1"=="--rebuild" set "REBUILD=1"
if not exist "frontend\dist\index.html" set "REBUILD=1"
if "%REBUILD%"=="1" (
    where npm >nul 2>&1 || (echo [PriceLab] Node.js is needed to build the frontend: https://nodejs.org & goto :fail)
    echo [PriceLab] Building the frontend...
    pushd frontend
    fc /b package-lock.json node_modules\.lock-stamp >nul 2>&1
    if errorlevel 1 (
        call npm ci --no-audit --no-fund || (popd & goto :fail)
        copy /y package-lock.json node_modules\.lock-stamp >nul
    )
    call npm run build || (popd & goto :fail)
    popd
)

echo [PriceLab] Starting at http://localhost:8000  (press Ctrl+C to stop)
cd backend
"..\%PY%" -m pricelab --open
exit /b %errorlevel%

:fail
echo [PriceLab] Start-up failed; see the messages above.
exit /b 1
