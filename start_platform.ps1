# start_platform.ps1 - CUDA GPU Acceleration Engine Platform Launcher
$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  CUDA GPU ACCELERATION ENGINE — PLATFORM LAUNCHER" -ForegroundColor Cyan
Write-Host "  Target: NVIDIA GeForce RTX 3050 6GB Laptop GPU (Ampere SM 8.6)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

# Locate Python
$pythonExe = "$projectRoot\.venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    $pythonExe = "$projectRoot\.venv-phase3\Scripts\python.exe"
}
if (-not (Test-Path $pythonExe)) {
    $pythonExe = "python"
}

Write-Host "[*] Checking Python environment: $pythonExe" -ForegroundColor Yellow
& $pythonExe -c "import torch; print('[+] PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

# Helper: verify dist/index.html and all referenced hashed /assets/* files exist
function Test-FrontendDistValid {
    param([string]$DistDir)
    $indexPath = Join-Path $DistDir "index.html"
    if (-not (Test-Path -LiteralPath $indexPath -PathType Leaf)) {
        return $false
    }
    $html = Get-Content -LiteralPath $indexPath -Raw -Encoding UTF8
    if ([string]::IsNullOrEmpty($html)) {
        return $false
    }
    $matches = [regex]::Matches($html, '(?:src|href)="(/assets/[^"]+)"')
    if ($matches.Count -eq 0) {
        return $false
    }
    foreach ($m in $matches) {
        $rel = $m.Groups[1].Value.TrimStart('/').Replace('/', '\')
        $assetPath = Join-Path $DistDir $rel
        if (-not (Test-Path -LiteralPath $assetPath -PathType Leaf)) {
            return $false
        }
    }
    return $true
}

# Ensure frontend static production bundle and referenced assets exist
$frontendDir = Join-Path $projectRoot "frontend"
$distDir = Join-Path $frontendDir "dist"
$nodeModulesDir = Join-Path $frontendDir "node_modules"

if (-not (Test-FrontendDistValid -DistDir $distDir)) {
    Write-Host "[*] Production frontend bundle missing or incomplete. Building static assets..." -ForegroundColor Yellow

    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        Write-Host "[-] Node.js / npm was not found on PATH. Please install Node.js 18+ and retry." -ForegroundColor Red
        exit 1
    }

    if (-not (Test-Path -LiteralPath $nodeModulesDir -PathType Container)) {
        Write-Host "[*] Frontend dependencies not found (frontend\node_modules). Running npm ci..." -ForegroundColor Yellow
        & npm --prefix $frontendDir ci
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[-] Frontend dependency installation (npm ci) failed!" -ForegroundColor Red
            exit 1
        }
    }

    & npm --prefix $frontendDir run build
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[-] Frontend build failed!" -ForegroundColor Red
        exit 1
    }

    if (-not (Test-FrontendDistValid -DistDir $distDir)) {
        Write-Host "[-] Frontend build completed, but dist\index.html or referenced hashed assets are missing!" -ForegroundColor Red
        exit 1
    }
}

# 1. Start Single-Server Production Service
Write-Host "[*] Starting Unified Single-Server Deployment on http://127.0.0.1:8000..." -ForegroundColor Yellow
$backendProcess = Start-Process -FilePath "cmd.exe" -ArgumentList "/c cd /d `"$projectRoot`" && set PYTHONPATH=`"$projectRoot`" && `"$pythonExe`" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000" -PassThru

Start-Sleep -Seconds 3

Write-Host "`n[OK] Unified Single-Server Platform Active:" -ForegroundColor Green
Write-Host "  - Web Dashboard:    http://127.0.0.1:8000/" -ForegroundColor Green
Write-Host "  - Backend API:      http://127.0.0.1:8000/api/health" -ForegroundColor Green
Write-Host "  - API Swagger Docs: http://127.0.0.1:8000/docs" -ForegroundColor Green

Start-Process "http://127.0.0.1:8000/"

