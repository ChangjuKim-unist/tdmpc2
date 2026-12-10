#!/usr/bin/env bash
# Design 56 driver on gpu1: leg-fault teachers with PPO 1000 iterations (IRG-v7c x2, leg DR, true fault), students, IRG-v7c
# own records and evaluations on design-54 logs 36-41 with the design-55 calibrated estimates. One Isaac job per GPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
d55=/mnt/newssd/cjkim/td/d55/run
exec 9>driver.lock
flock -n 9
echo "$(date -Iseconds) design 56 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students logs train
LOGS=(36 37 38 39 40 41)
for log in "${LOGS[@]}"; do
    mkdir -p "logs/test_$log" "own/$log"
    for s in s03 s06; do [[ -d logs/test_$log/$s ]] || cp -R "$d55/logs/test_$log/$s" "logs/test_$log/"; done
    cmp "$d55/logs/test_$log/s06/observations.npz" "logs/test_$log/s06/observations.npz"
    cp -n "$d55/logs/test_$log/estimate.json" "$d55/logs/test_$log/d54_estimate.json" "logs/test_$log/"
    cmp "$d55/logs/test_$log/estimate.json" "logs/test_$log/estimate.json"
    [[ -d train/$log ]] || cp -R "$d55/train/$log" train/
done
cp -n "$d55/calibration.json" .
pool() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d54_slot.sh; }
export D53_ITERS=1000
teachers=(
    "scripts/d53_teacher.sh FL000 dr:FL:0.00,0.05 d56_ndr 72 73 75 76"
    "scripts/d53_teacher.sh FL005 dr:FL:0.00,0.10 d56_ndr 71 74"
    "scripts/d53_teacher.sh dr dr d56_dr 71 72 73 74 75 76"
    "scripts/d53_teacher.sh orc FL:0 d56_orc 71 72 73 74 75 76"
)
pool 4 "${teachers[@]}" || true
echo "$(date -Iseconds) finished teachers and students"
rec=(); for log in "${LOGS[@]}"; do rec+=("scripts/d56_job.sh record $log"); done
pool 4 "${rec[@]}" || true
echo "$(date -Iseconds) finished own records"
ev=(); for log in "${LOGS[@]}"; do for arm in irg7c irg7c_repaired; do ev+=("scripts/d56_job.sh eval $arm $log"); done; done
for log in "${LOGS[@]}"; do for arm in dr_student dr_student_repaired oracle_student; do ev+=("scripts/d56_job.sh eval $arm $log"); done; done
pool 4 "${ev[@]}" || true
echo "$(date -Iseconds) finished evals"
date -Iseconds > finished.txt
