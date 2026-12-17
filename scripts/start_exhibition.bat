@echo off
setlocal
cd /d "%~dp0.."
echo Starting Pokemon Champions VGC Exhibition Server at http://127.0.0.1:8787 ...
"C:\Users\Aaron\miniconda3\envs\PokemonChampBot\python.exe" "scripts\run_exhibition_server.py" --host 127.0.0.1 --port 8787 --open-browser
pause
