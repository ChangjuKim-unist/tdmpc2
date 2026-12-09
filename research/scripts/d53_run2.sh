#!/usr/bin/env bash
# Design 53 driver, second start (execution record): the first driver's teachers failed on an argv bug in d53_expert.py
# before any training. Teachers restart under new folder names (teacher_orcv2, teacher_drv2); the first driver's MPPI evals
# keep running on GPUs 2-3. Then the student evals.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver2.lock
flock -n 9
echo "$(date -Iseconds) design 53 second driver starting"
sha256sum scripts/*.py scripts/*.sh > sources2.sha256
jobs=("scripts/d53_teacher.sh orcv2 FL:0 d53_orc 71 72 73 74 75 76" "scripts/d53_teacher.sh drv2 dr d53_dr 71 72 73 74 75 76")
printf '%s\n' "${jobs[@]}" | xargs -P 2 -L 1 bash scripts/d53_slot.sh 0
echo "$(date -Iseconds) finished teachers"
until [[ $(ls eval/*/mppi/finished.txt 2>/dev/null | wc -l) -ge 6 ]]; do sleep 60; done
echo "$(date -Iseconds) MPPI evals present"
slot() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d46_slot.sh "$n"; }
jobs=()
for log in 30 31 32 33 34 35; do for arm in oracle_student dr_student; do jobs+=("scripts/d53_job.sh eval $arm $log"); done; done
slot 4 "${jobs[@]}"
date -Iseconds > finished.txt
