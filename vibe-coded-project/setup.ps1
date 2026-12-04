# One-command bootstrap for Windows from inside vibe-coded-project\
# Usage: powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

$Py = "$Root\.venv\Scripts\python.exe"
$Pip = "$Root\.venv\Scripts\pip.exe"

& $Py -m pip install --upgrade pip
& $Pip install -r requirements.txt
& $Py scripts\download_models.py

if (-not (Test-Path "data\raw\hand_features.csv") -or -not (Test-Path "data\raw\face_features.csv")) {
    & $Py scripts\generate_synthetic_data.py --n-per-class 120
}

& $Py -m src.models.train

Write-Host ""
Write-Host "Setup complete."
Write-Host "Launch the desktop app:  run_app.bat"
Write-Host "Launch the CLI:          .venv\Scripts\python.exe -m src.app"
Write-Host "Run tests:               .venv\Scripts\pytest.exe -q"
