@echo off
setlocal
cd /d "%~dp0.."
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0capture_direct_text.ps1" %*
exit /b %errorlevel%
