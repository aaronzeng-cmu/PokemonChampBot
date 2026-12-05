#!/bin/bash
# Continue a replication run whose lineages are complete: remaining arms, plays and analysis.
# Arms that already completed normally (sealed run-manifest.json) are kept and skipped; nothing else is rerun.
# Usage: bash scripts/selfplay_m4_replication_continue.sh tmp/selfplay-m4-replication-01
set -euo pipefail
cd "$(dirname "$0")/.."
source tmp/selfplay-m4-lineage-calibration-01/launch-env.sh
PY=/c/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe
OUT=${1:?replication folder}; L=$OUT/lineages
# Parents exist before any wave: concurrent creation of a shared parent broke one arm's output check (race).
mkdir -p "$OUT/arms" "$OUT/plays" "$OUT/logs"
for s in $(seq 2026112801 2026112809); do test -e "$L/p3bs-$s/run-manifest.json" || { echo "missing lineage $s"; exit 1; }; done
date +%s > "$OUT/continued.txt"

wave() {
  local pids=() status=0
  for job in "$@"; do eval "$job" & pids+=($!); sleep 2; done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if [ "$status" -ne 0 ]; then echo "wave failed: $*" >> "$OUT/logs/failure-continue.txt"; exit 1; fi
}
job() {  # arm seed: skip a sealed arm
  local arm=$1 seed=$2 dir=$OUT/arms/$1-$2
  if [ -e "$dir/run-manifest.json" ]; then echo "true"; return; fi
  echo "$PY scripts/selfplay_m4_replication.py $arm --basis $OUT/basis --seed $seed --lineages $L --out $dir > $OUT/logs/$arm-$seed.log 2>&1"
}
SEEDS=($(seq 2026112801 2026112809))
for i in 0 3 6; do
  for arm in control teacher; do
    wave "$(job $arm ${SEEDS[$i]})" "$(job $arm ${SEEDS[$((i+1))]})" "$(job $arm ${SEEDS[$((i+2))]})"
  done
done
play() { echo "$PY scripts/selfplay_m4_replication.py play --basis $OUT/basis --seed $1 --lineages $L --arms $OUT/arms --out $OUT/plays/play-$1 > $OUT/logs/play-$1.log 2>&1"; }
for i in 0 3 6; do
  wave "$(play ${SEEDS[$i]})" "$(play ${SEEDS[$((i+1))]})" "$(play ${SEEDS[$((i+2))]})"
done
$PY scripts/selfplay_m4_replication.py analyze --basis "$OUT/basis" --plays "$OUT/plays" --out "$OUT/analysis" > "$OUT/logs/analyze.log" 2>&1
date +%s > "$OUT/finished.txt"
