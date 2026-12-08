#!/usr/bin/env bash
# Design 43 driver on gpu1: retrain nominal/true students, check the estimated students, then 24 paired evaluations.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
td=/mnt/newssd/cjkim/td/d43
for arm in nominal oracle; do mkdir -p "$td/retrain/$arm/scripts"; cp scripts/d41_*.py scripts/d41_job.sh scripts/d37_eval.py scripts/d43_retrain.sh "$td/retrain/$arm/scripts/"; done
if [[ ! -s retrain-complete.txt ]]; then
    bash "$td/retrain/nominal/scripts/d43_retrain.sh" nominal 0 1 > retrain-nominal.log 2>&1 & a=$!
    bash "$td/retrain/oracle/scripts/d43_retrain.sh" oracle 2 3 > retrain-oracle.log 2>&1 & b=$!
    wait $a; wait $b
    date -Iseconds > retrain-complete.txt
fi
bash scripts/d43_students.sh
wave() {
    local gpu=0 ret=0; local -a pids=() args=()
    for job in "$@"; do
        read -ra args <<< "$job"
        bash scripts/d43_job.sh "$gpu" "${args[@]}" & pids+=("$!"); gpu=$((gpu+1))
    done
    for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
    if ((ret)); then echo "$(date -Iseconds) FAILED: $*"; return 1; fi
    echo "$(date -Iseconds) finished: $*"
}
wave "validate baseline 1 12" "validate student 1 12" "validate student 1 13" "validate student 1 14"
wave "validate baseline 2 12" "validate student 2 12" "validate student 2 13" "validate student 2 14"
for log in 12 13 14; do
    wave "eval irg2 $log" "eval ft $log" "eval fallback $log" "eval nominal_mppi $log"
    wave "eval nominal_student $log" "eval perbout $log" "eval ungated $log" "eval oracle_student $log"
done
date -Iseconds > finished.txt
