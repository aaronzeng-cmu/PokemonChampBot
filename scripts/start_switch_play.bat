@echo off
setlocal
cd /d "%~dp0\.."
"C:\Users\Aaron\miniconda3\envs\PokemonChampBot\python.exe" -u scripts\run_switch_play.py %*
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
