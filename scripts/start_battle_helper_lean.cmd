@echo off
cd /d "%~dp0.."
start "" "C:\Users\Aaron\miniconda3\envs\PokemonChampBot\pythonw.exe" scripts\run_battle_helper_lean.py --live %*
