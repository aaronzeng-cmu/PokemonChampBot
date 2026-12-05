#!/bin/bash
# Prospective heuristic-teacher replication (docs/selfplay/M4_TEACHER_REPLICATION.md).
# DO NOT RUN WITHOUT THE OWNER'S FUNDING DECISION: one logical experiment of about 8-9 hours.
# Usage: bash scripts/selfplay_m4_replication_pipeline.sh tmp/selfplay-m4-replication-01
set -euo pipefail
cd "$(dirname "$0")/.."
source tmp/selfplay-m4-lineage-calibration-01/launch-env.sh
PY=/c/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe
OUT=${1:?output folder under tmp/}; L=$OUT/lineages; mkdir -p "$OUT/logs" "$L"
date +%s > "$OUT/started.txt"
$PY scripts/selfplay_m4_replication.py prepare --out "$OUT/basis" > "$OUT/logs/prepare.log" 2>&1

wave() {
  # Run the jobs in parallel; stop the whole pipeline if any of them fails.
  local pids=() status=0
  for job in "$@"; do eval "$job" & pids+=($!); done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if [ "$status" -ne 0 ]; then echo "wave failed: $*" >> "$OUT/logs/failure.txt"; exit 1; fi
}
for c in 0 1 2; do
  m=(); o=(); s=()
  for j in 0 1 2; do m+=($((2026112601+3*c+j))); o+=($((2026112701+3*c+j))); s+=($((2026112801+3*c+j))); done
  wave "$PY scripts/selfplay_lineage.py p3bm --seed ${m[0]} --out $L/p3bm-${m[0]} > $OUT/logs/p3bm-${m[0]}.log 2>&1" \
       "$PY scripts/selfplay_lineage.py p3bm --seed ${m[1]} --out $L/p3bm-${m[1]} > $OUT/logs/p3bm-${m[1]}.log 2>&1" \
       "$PY scripts/selfplay_lineage.py p3bm --seed ${m[2]} --out $L/p3bm-${m[2]} > $OUT/logs/p3bm-${m[2]}.log 2>&1"
  wave "$PY scripts/selfplay_lineage.py p3bo --seed ${o[0]} --parent $L/p3bm-${m[0]} --cohort $L/cohort-$c > $OUT/logs/p3bo-${o[0]}.log 2>&1" \
       "$PY scripts/selfplay_lineage.py p3bo --seed ${o[1]} --parent $L/p3bm-${m[1]} --cohort $L/cohort-$c > $OUT/logs/p3bo-${o[1]}.log 2>&1" \
       "$PY scripts/selfplay_lineage.py p3bo --seed ${o[2]} --parent $L/p3bm-${m[2]} --cohort $L/cohort-$c > $OUT/logs/p3bo-${o[2]}.log 2>&1"
  $PY scripts/selfplay_lineage.py cohort --cohort "$L/cohort-$c" --seeds "${o[@]}" > "$OUT/logs/cohort-$c.log" 2>&1
  $PY scripts/selfplay_lineage.py dataset --cohort "$L/cohort-$c" --p3bs-seeds "${s[@]}" --out "$L/dataset-$c" > "$OUT/logs/dataset-$c.log" 2>&1
  wave "$PY scripts/selfplay_lineage.py p3bs --seed ${s[0]} --cohort $L/cohort-$c --p3bs-seeds ${s[*]} --data $L/dataset-$c --out $L/p3bs-${s[0]} > $OUT/logs/p3bs-${s[0]}.log 2>&1" \
       "$PY scripts/selfplay_lineage.py p3bs --seed ${s[1]} --cohort $L/cohort-$c --p3bs-seeds ${s[*]} --data $L/dataset-$c --out $L/p3bs-${s[1]} > $OUT/logs/p3bs-${s[1]}.log 2>&1" \
       "$PY scripts/selfplay_lineage.py p3bs --seed ${s[2]} --cohort $L/cohort-$c --p3bs-seeds ${s[*]} --data $L/dataset-$c --out $L/p3bs-${s[2]} > $OUT/logs/p3bs-${s[2]}.log 2>&1"
done

SEEDS=($(seq 2026112801 2026112809))
for i in 0 3 6; do
  for arm in control teacher; do
    wave "$PY scripts/selfplay_m4_replication.py $arm --basis $OUT/basis --seed ${SEEDS[$i]} --lineages $L --out $OUT/arms/$arm-${SEEDS[$i]} > $OUT/logs/$arm-${SEEDS[$i]}.log 2>&1" \
         "$PY scripts/selfplay_m4_replication.py $arm --basis $OUT/basis --seed ${SEEDS[$((i+1))]} --lineages $L --out $OUT/arms/$arm-${SEEDS[$((i+1))]} > $OUT/logs/$arm-${SEEDS[$((i+1))]}.log 2>&1" \
         "$PY scripts/selfplay_m4_replication.py $arm --basis $OUT/basis --seed ${SEEDS[$((i+2))]} --lineages $L --out $OUT/arms/$arm-${SEEDS[$((i+2))]} > $OUT/logs/$arm-${SEEDS[$((i+2))]}.log 2>&1"
  done
done
for i in 0 3 6; do
  wave "$PY scripts/selfplay_m4_replication.py play --basis $OUT/basis --seed ${SEEDS[$i]} --lineages $L --arms $OUT/arms --out $OUT/plays/play-${SEEDS[$i]} > $OUT/logs/play-${SEEDS[$i]}.log 2>&1" \
       "$PY scripts/selfplay_m4_replication.py play --basis $OUT/basis --seed ${SEEDS[$((i+1))]} --lineages $L --arms $OUT/arms --out $OUT/plays/play-${SEEDS[$((i+1))]} > $OUT/logs/play-${SEEDS[$((i+1))]}.log 2>&1" \
       "$PY scripts/selfplay_m4_replication.py play --basis $OUT/basis --seed ${SEEDS[$((i+2))]} --lineages $L --arms $OUT/arms --out $OUT/plays/play-${SEEDS[$((i+2))]} > $OUT/logs/play-${SEEDS[$((i+2))]}.log 2>&1"
done
$PY scripts/selfplay_m4_replication.py analyze --basis "$OUT/basis" --plays "$OUT/plays" --out "$OUT/analysis" > "$OUT/logs/analyze.log" 2>&1
date +%s > "$OUT/finished.txt"
