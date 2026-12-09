#!/usr/bin/env bash
# Design 53 driver on gpu1 (stage A of the one-leg fault): unadapted-MPPI eligibility evals and two teachers
# (true fault FL K_p = 0; leg DR) with six DAgger students each, then student evals. One Isaac job per GPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
echo "$(date -Iseconds) design 53 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students
slot() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d46_slot.sh "$n"; }
LOGS=(30 31 32 33 34 35)
# GPUs 0-1: the two teachers (slots 0 and 1 of a 2-slot pool); GPUs 2-3: the MPPI evals (slots 2 and 3).
(
    jobs=("scripts/d53_teacher.sh orc FL:0 d53_orc 71 72 73 74 75 76" "scripts/d53_teacher.sh dr dr d53_dr 71 72 73 74 75 76")
    printf '%s\n' "${jobs[@]}" | xargs -P 2 -L 1 bash scripts/d53_slot.sh 0
) &
teachers=$!
(
    jobs=()
    for log in "${LOGS[@]}"; do jobs+=("scripts/d53_job.sh eval mppi $log"); done
    printf '%s\n' "${jobs[@]}" | xargs -P 2 -L 1 bash scripts/d53_slot.sh 2
) &
mppi=$!
wait $teachers
wait $mppi
echo "$(date -Iseconds) finished teachers and MPPI evals"
jobs=()
for log in "${LOGS[@]}"; do for arm in oracle_student dr_student; do jobs+=("scripts/d53_job.sh eval $arm $log"); done; done
slot 4 "${jobs[@]}"
date -Iseconds > finished.txt
