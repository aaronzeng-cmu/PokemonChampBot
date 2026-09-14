@echo off
setlocal
pushd "%~dp0.."
if errorlevel 1 exit /b 1
set "captureId=auto_fast_%RANDOM%_%RANDOM%"
echo Starting no-tap capture: %captureId%
echo Lossless gzip backend, target 2 fps. Press Ctrl+C to stop.
call conda run --no-capture-output -n PokemonChampBot python -m src.cv_bridge.shadow_loop ^
  --format doubles --auto-team --team-manifest teams/live_team_manifest.json ^
  --marginal-shadow --marginal-shadow-lock models/experiments/deployable_marginal_selector_v1/candidate_lock.json ^
  --marginal-shadow-controller models/experiments/deployable_marginal_selector_v1/marginal_shadow_controller_v1.json ^
  --device cuda --max-battles 1 --stability-frames 1 ^
  --temporal-control --capture-backend adb-gzip --capture-interval 0.5 --poll 0 --frame-buffer-size 32 ^
  --record-frames "logs/cv_bridge/raw_frames/%captureId%" ^
  --screenshot-dir "logs/cv_bridge/marginal_shadow/%captureId%"
set "captureExitCode=%ERRORLEVEL%"
popd
exit /b %captureExitCode%
