@echo off
REM One-command Windows bootstrap wrapper
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
