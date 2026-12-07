@echo off
setlocal enabledelayedexpansion

echo ======================================================================
echo   CUDA GPU ACCELERATION ENGINE — PLATFORM LAUNCHER
echo   Target: NVIDIA GeForce RTX 3050 6GB Laptop GPU (Ampere SM 8.6)
echo ======================================================================

set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"

:: Locate Python in virtual environment
if exist "%PROJECT_ROOT%.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%PROJECT_ROOT%.venv\Scripts\python.exe"
) else if exist "%PROJECT_ROOT%.venv-phase3\Scripts\python.exe" (
    set "PYTHON_EXE=%PROJECT_ROOT%.venv-phase3\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo [*] Using Python: %PYTHON_EXE%
"%PYTHON_EXE%" -c "import torch; print('[+] PyTorch Version:', torch.__version__, '| CUDA Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
if errorlevel 1 (
    echo [-] Python environment check failed. Please ensure dependencies are installed via requirements.txt.
    pause
    exit /b 1
)

:: Ensure frontend static production bundle and referenced assets exist
set "NEED_FRONTEND_BUILD=0"
if not exist "%PROJECT_ROOT%frontend\dist\index.html" set "NEED_FRONTEND_BUILD=1"
if "!NEED_FRONTEND_BUILD!"=="0" "%PYTHON_EXE%" -B -c "import re, sys; from pathlib import Path; dist = Path(sys.argv[1]); html = (dist / 'index.html').read_text(encoding='utf-8'); q = chr(34); refs = re.findall(r'(?:src|href)=' + q + r'(/assets/[^' + q + r']+)' + q, html); sys.exit(0 if refs and all((dist / r.lstrip('/')).is_file() for r in refs) else 1)" "%PROJECT_ROOT%frontend\dist"
if errorlevel 1 set "NEED_FRONTEND_BUILD=1"
if "!NEED_FRONTEND_BUILD!"=="1" echo [*] Production frontend bundle missing or incomplete. Building static assets...
set "NPM_MISSING=0"
if "!NEED_FRONTEND_BUILD!"=="1" where npm >nul 2>&1
if "!NEED_FRONTEND_BUILD!"=="1" if errorlevel 1 set "NPM_MISSING=1"
if "!NPM_MISSING!"=="1" (
    echo [-] Node.js / npm was not found on PATH. Please install Node.js 18+ and retry.
    pause
    exit /b 1
)
set "NEED_NPM_CI=0"
if "!NEED_FRONTEND_BUILD!"=="1" if not exist "%PROJECT_ROOT%frontend\node_modules" set "NEED_NPM_CI=1"
if "!NEED_NPM_CI!"=="1" echo [*] Frontend dependencies not found ^(frontend\node_modules^). Running npm ci...
set "NPM_CI_ERR=0"
if "!NEED_NPM_CI!"=="1" call npm --prefix "%PROJECT_ROOT%frontend" ci
if "!NEED_NPM_CI!"=="1" if errorlevel 1 set "NPM_CI_ERR=1"
if "!NPM_CI_ERR!"=="1" (
    echo [-] Frontend dependency installation ^(npm ci^) failed!
    pause
    exit /b 1
)
set "NPM_BUILD_ERR=0"
if "!NEED_FRONTEND_BUILD!"=="1" call npm --prefix "%PROJECT_ROOT%frontend" run build
if "!NEED_FRONTEND_BUILD!"=="1" if errorlevel 1 set "NPM_BUILD_ERR=1"
if "!NPM_BUILD_ERR!"=="1" (
    echo [-] Frontend build failed!
    pause
    exit /b 1
)
set "POST_BUILD_ERR=0"
if "!NEED_FRONTEND_BUILD!"=="1" "%PYTHON_EXE%" -B -c "import re, sys; from pathlib import Path; dist = Path(sys.argv[1]); idx = dist / 'index.html'; html = idx.read_text(encoding='utf-8') if idx.is_file() else ''; q = chr(34); refs = re.findall(r'(?:src|href)=' + q + r'(/assets/[^' + q + r']+)' + q, html); sys.exit(0 if refs and all((dist / r.lstrip('/')).is_file() for r in refs) else 1)" "%PROJECT_ROOT%frontend\dist"
if "!NEED_FRONTEND_BUILD!"=="1" if errorlevel 1 set "POST_BUILD_ERR=1"
if "!POST_BUILD_ERR!"=="1" (
    echo [-] Frontend build completed, but dist\index.html or referenced hashed assets are missing!
    pause
    exit /b 1
)

echo [*] Starting Single-Server Production Daemon on http://127.0.0.1:8000...
start "CUDA Acceleration Engine - Single Server" cmd /c "cd /d %PROJECT_ROOT% && set PYTHONPATH=%PROJECT_ROOT% && "%PYTHON_EXE%" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"

:: Brief wait for server port binding
timeout /t 3 /nobreak >nul

echo ======================================================================
echo [OK] Unified Single-Server Deployment Active:
echo   - Web Dashboard:  http://127.0.0.1:8000/
echo   - API Root:       http://127.0.0.1:8000/api/health
echo   - API Swagger:    http://127.0.0.1:8000/docs
echo ======================================================================

:: Open unified single-server entrypoint in default browser
start http://127.0.0.1:8000/

exit /b 0

