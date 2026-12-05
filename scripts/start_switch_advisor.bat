@echo off
cd /d "%~dp0\.."
echo Starting Switch 1.3.0 Live VGC Shadow Advisor (OBS Virtual Camera)...
echo Make sure OBS Studio has BOTH "Start Recording" and "Start Virtual Camera" enabled!
echo.
C:\Users\Aaron\miniconda3\envs\PokemonChampBot\python.exe -u scripts\run_switch_live_advisor.py --source obs --team teams\reg_md_team.txt --port 8788 %*
pause
