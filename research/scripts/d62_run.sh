#!/usr/bin/env bash
# Design 62 driver on gpu1 (copy of d61_run.sh): three teachers with the evaluation hold (IRG-v7c FL000, FL005; leg DR), the design-58 distillation (3 shared steps,
# 12 seed chains), teacher checks (18) and IRG-v7c own records (6), then 24 evaluations on design-54 logs 36-41. One Isaac job per GPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
d59=/mnt/newssd/cjkim/td/d59/run
exec 9>driver.lock
flock -n 9
echo "$(date -Iseconds) design 62 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students logs train
LOGS=(36 37 38 39 40 41)
for log in "${LOGS[@]}"; do
    mkdir -p "logs/test_$log" "own/$log"
    for s in s03 s06; do [[ -d logs/test_$log/$s ]] || cp -R "$d59/logs/test_$log/$s" "logs/test_$log/"; done
    cmp "$d59/logs/test_$log/s06/observations.npz" "logs/test_$log/s06/observations.npz"
    cp -n "$d59/logs/test_$log/estimate.json" "$d59/logs/test_$log/d54_estimate.json" "logs/test_$log/"
    cmp "$d59/logs/test_$log/estimate.json" "logs/test_$log/estimate.json"
    [[ -d train/$log ]] || cp -R "$d59/train/$log" train/
done
cp -n "$d59/calibration.json" .
pool() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d54_slot.sh; }
A="FL000 dr:FL:0.00,0.05"; B="FL005 dr:FL:0.00,0.10"; C="dr dr"
pool 3 "scripts/d62_teacher.sh $A" "scripts/d62_teacher.sh $B" "scripts/d62_teacher.sh $C"
echo "$(date -Iseconds) finished teachers"
dfiles=(d41_collect.py d41_train.py d53_dagger_job.sh d53_collect.py d53_legpatch.py leg_fault.py d37_eval.py)
for name in FL000 FL005 dr; do
    ret="teacher_$name/dagger"
    test -s "$ret/checkpoints/students/d39_student/params.pkl"
    mkdir -p "$ret/scripts" "$ret/checkpoints/models"
    cp -n "${dfiles[@]/#/scripts/}" "$ret/scripts/"
    for f in "${dfiles[@]}"; do cmp "scripts/$f" "$ret/scripts/$f"; done
done
pool 3 "scripts/d62_chain.sh $A d62_ndr shared" "scripts/d62_chain.sh $B d62_ndr shared" "scripts/d62_chain.sh $C d62_dr shared"
chains=()
for s in 72 73 75 76; do chains+=("scripts/d62_chain.sh $A d62_ndr $s"); done
for s in 71 74; do chains+=("scripts/d62_chain.sh $B d62_ndr $s"); done
for s in 71 72 73 74 75 76; do chains+=("scripts/d62_chain.sh $C d62_dr $s"); done
pool 4 "${chains[@]}" || true
echo "$(date -Iseconds) finished students"
jobs=(); for log in "${LOGS[@]}"; do jobs+=("scripts/d62_job.sh record $log"); done
for arm in teacher_FL005 teacher_FL000 teacher_dr; do for log in "${LOGS[@]}"; do jobs+=("scripts/d62_job.sh eval $arm $log"); done; done
pool 4 "${jobs[@]}" || true
echo "$(date -Iseconds) finished own records and teacher checks"
ev=(); for log in "${LOGS[@]}"; do for arm in irg7c irg7c_repaired dr_student dr_student_repaired; do ev+=("scripts/d62_job.sh eval $arm $log"); done; done
pool 4 "${ev[@]}" || true
echo "$(date -Iseconds) finished evals"
date -Iseconds > finished.txt
