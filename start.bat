@echo off
rem PriceLab one-command start (Windows).
rem   1. create .venv with Python 3.12 if it is missing   2. install the pinned Python packages when they change
rem   3. build the frontend if needed                     4. serve everything at http://localhost:8000 and open it
rem Use "start.bat --rebuild" to force a fresh frontend build; set PRICELAB_PORT to use another port.
setlocal
cd /d "%~dp0"
if not defined PRICELAB_PORT set "PRICELAB_PORT=8000"
set "PY=.venv\Scripts\python.exe"
set "IS_PY312=import sys; sys.exit(sys.version_info[:2] != (3, 12))"

if exist "%PY%" (
    "%PY%" -c "%IS_PY312%" >nul 2>&1 || (
        echo [PriceLab] The existing .venv is not Python 3.12; recreating it...
        rmdir /s /q .venv
    )
)
if not exist "%PY%" (
    echo [PriceLab] Creating the Python virtual environment ^(Python 3.12^)...
    py -3.12 -m venv .venv >nul 2>&1 || python -m venv .venv >nul 2>&1
)
"%PY%" -c "%IS_PY312%" >nul 2>&1 || (
    if exist .venv rmdir /s /q .venv
    echo [PriceLab] PriceLab needs Python 3.12. Install it from https://www.python.org/downloads/
    echo [PriceLab] or with "winget install Python.Python.3.12", then run start.bat again.
    goto :fail
)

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
    where npm >nul 2>&1 || (echo [PriceLab] Node.js 20.19+ or 22.12+ is needed to build the frontend: https://nodejs.org & goto :fail)
    node -e "const [a, b] = process.versions.node.split('.').map(Number); process.exit(a > 22 || (a === 22 && b >= 12) || (a === 20 && b >= 19) ? 0 : 1)" >nul 2>&1 || (echo [PriceLab] Node.js 20.19+ or 22.12+ is needed to build the frontend: https://nodejs.org & goto :fail)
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

echo [PriceLab] Starting at http://localhost:%PRICELAB_PORT%  (press Ctrl+C to stop)
cd backend
"..\%PY%" -m pricelab --open --port %PRICELAB_PORT%
exit /b %errorlevel%

:fail
echo [PriceLab] Start-up failed; see the messages above.
exit /b 1
