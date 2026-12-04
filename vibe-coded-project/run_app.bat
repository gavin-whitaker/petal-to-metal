@echo off
REM Launch the Multimodal Assistant desktop app from source on Windows.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe -m app %*
) else (
    python -m app %*
)
