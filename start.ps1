# MoodDJ one-click launcher
# Usage: run  .\start.ps1  in the project root, or double-click start.bat
# To stop: close the two spawned windows (or Ctrl+C in them).
#          The Postgres container keeps running in the background.

# NOTE: do NOT set $ErrorActionPreference = "Stop" globally here.
# Native commands (docker) writing to stderr would otherwise throw a
# terminating NativeCommandError on a fresh boot and kill the script
# before any window opens. We guard each external call explicitly instead.

$Root      = $PSScriptRoot
$Frontend  = Join-Path $Root "src\frontend"
$CondaPy   = "D:\Anaconda3\envs\llm\python.exe"                 # conda env with backend deps
$DockerExe = "C:\Program Files\Docker\Docker\Docker Desktop.exe" # Docker Desktop app

function Test-DockerUp {
    try { docker info --format "{{.ServerVersion}}" 2>$null | Out-Null; return ($LASTEXITCODE -eq 0) }
    catch { return $false }
}

Write-Host "[1/4] Checking Docker Desktop..." -ForegroundColor Cyan
if (Test-DockerUp) {
    Write-Host "  ok - docker daemon is up" -ForegroundColor Green
} else {
    Write-Host "  ... docker not ready, launching Docker Desktop (cold boot can take a while)" -ForegroundColor DarkGray
    if (Test-Path $DockerExe) { Start-Process $DockerExe | Out-Null }
    $dockerReady = $false
    foreach ($i in 1..60) {
        Start-Sleep -Seconds 2
        if (Test-DockerUp) { $dockerReady = $true; break }
    }
    if ($dockerReady) { Write-Host "  ok - docker daemon is up" -ForegroundColor Green }
    else { Write-Host "  ! docker still not ready after 120s. Start Docker Desktop manually, then re-run." -ForegroundColor Yellow }
}

Write-Host "[2/4] Starting Postgres container..." -ForegroundColor Cyan
docker start mooddj-postgres 2>$null | Out-Null
if ($LASTEXITCODE -eq 0) { Write-Host "  ok - postgres is up" -ForegroundColor Green }
else { Write-Host "  ! could not start mooddj-postgres (is the container created? Docker running?)" -ForegroundColor Yellow }

Write-Host "[3/4] Starting backend (FastAPI :8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "cd '$Root'; & '$CondaPy' run.py"
)
Write-Host "  ok - backend window opened" -ForegroundColor Green

Write-Host "  ... waiting for backend /health (imports torch/langgraph, ~15s)" -ForegroundColor DarkGray
$ready = $false
foreach ($i in 1..40) {
    try {
        $h = Invoke-WebRequest -Uri "http://localhost:8000/health" -UseBasicParsing -TimeoutSec 2
        if ($h.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Seconds 1
}
if ($ready) { Write-Host "  ok - backend is healthy" -ForegroundColor Green }
else { Write-Host "  ! backend not healthy after 40s; starting frontend anyway (Ctrl+R later)" -ForegroundColor Yellow }

Write-Host "[4/4] Starting desktop frontend (Tauri + Next.js)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit", "-Command",
    "cd '$Frontend'; npm run tauri dev"
)
Write-Host "  ok - frontend window opened" -ForegroundColor Green

Write-Host ""
Write-Host "All services launched. Backend and frontend logs are in their own windows." -ForegroundColor Cyan
Start-Sleep -Seconds 3
