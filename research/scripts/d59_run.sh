#!/usr/bin/env bash
# Design 59 driver on gpu1: the design-58 distillation on the design-56 IRG-v7c (FL000, FL005) and leg-DR teachers (3 shared
# steps, 12 seed chains), IRG-v7c own records, then 24 evaluations on design-54 logs 36-41. One Isaac job per GPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
d56=/mnt/newssd/cjkim/td/d56/run
exec 9>driver.lock
flock -n 9
echo "$(date -Iseconds) design 59 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students logs train
LOGS=(36 37 38 39 40 41)
for log in "${LOGS[@]}"; do
    mkdir -p "logs/test_$log" "own/$log"
    for s in s03 s06; do [[ -d logs/test_$log/$s ]] || cp -R "$d56/logs/test_$log/$s" "logs/test_$log/"; done
    cmp "$d56/logs/test_$log/s06/observations.npz" "logs/test_$log/s06/observations.npz"
    cp -n "$d56/logs/test_$log/estimate.json" "$d56/logs/test_$log/d54_estimate.json" "logs/test_$log/"
    cmp "$d56/logs/test_$log/estimate.json" "logs/test_$log/estimate.json"
    [[ -d train/$log ]] || cp -R "$d56/train/$log" train/
done
cp -n "$d56/calibration.json" .
dfiles=(d41_collect.py d41_train.py d53_dagger_job.sh d53_collect.py d53_legpatch.py leg_fault.py d37_eval.py)
for name in FL000 FL005 dr; do
    ret="teacher_$name/dagger"
    mkdir -p "$ret/scripts" "$ret/checkpoints/students" "$ret/checkpoints/models"  # models: mount point inside the read-only mount
    cp -n "${dfiles[@]/#/scripts/}" "$ret/scripts/"
    for f in "${dfiles[@]}"; do cmp "scripts/$f" "$ret/scripts/$f"; done
    bc="$d56/teacher_$name/dagger/checkpoints/students/d39_student"
    [[ -d $ret/checkpoints/students/d39_student ]] || cp -R "$bc" "$ret/checkpoints/students/"
    cmp "$bc/params.pkl" "$ret/checkpoints/students/d39_student/params.pkl"
done
pool() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d54_slot.sh; }
A="FL000 dr:FL:0.00,0.05 d59_ndr"; B="FL005 dr:FL:0.00,0.10 d59_ndr"; C="dr dr d59_dr"
pool 3 "scripts/d59_chain.sh $A shared" "scripts/d59_chain.sh $B shared" "scripts/d59_chain.sh $C shared"
chains=()
for s in 72 73 75 76; do chains+=("scripts/d59_chain.sh $A $s"); done
for s in 71 74; do chains+=("scripts/d59_chain.sh $B $s"); done
for s in 71 72 73 74 75 76; do chains+=("scripts/d59_chain.sh $C $s"); done
pool 4 "${chains[@]}" || true
echo "$(date -Iseconds) finished students"
rec=(); for log in "${LOGS[@]}"; do rec+=("scripts/d59_job.sh record $log"); done
pool 4 "${rec[@]}" || true
echo "$(date -Iseconds) finished own records"
ev=(); for log in "${LOGS[@]}"; do for arm in irg7c irg7c_repaired dr_student dr_student_repaired; do ev+=("scripts/d59_job.sh eval $arm $log"); done; done
pool 4 "${ev[@]}" || true
echo "$(date -Iseconds) finished evals"
date -Iseconds > finished.txt
