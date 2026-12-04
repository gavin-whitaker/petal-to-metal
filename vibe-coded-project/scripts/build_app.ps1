# Build "Multimodal Assistant.exe" on Windows using PyInstaller.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\build_app.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$Py = if ($env:PYTHON) { $env:PYTHON } elseif (Test-Path "$Root\.venv\Scripts\python.exe") { "$Root\.venv\Scripts\python.exe" } else { "python" }

Write-Host "Rendering icon..."
$env:QT_QPA_PLATFORM = "offscreen"
& $Py packaging\make_icon.py

Write-Host "Running PyInstaller..."
& $Py -m PyInstaller --noconfirm --clean --distpath "$Root\dist" --workpath "$Root\build" packaging\MultimodalAssistant.spec

Write-Host "Built dist\Multimodal Assistant\Multimodal Assistant.exe"
