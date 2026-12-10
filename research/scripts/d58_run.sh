#!/usr/bin/env bash
# Design 58 driver on gpu1: DAgger 6 rounds x 4096 labels per env on the design-56 true-fault teacher (shared round 1, then six
# seed chains), then 36 student evaluations (rounds 1-6 x logs 36-41, round 6 first). One Isaac job per GPU (d54_slot.sh).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
echo "$(date -Iseconds) design 58 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
src56=/mnt/newssd/cjkim/td/d56/run/teacher_orc
ret=teacher_orc/dagger
mkdir -p checkpoints/models checkpoints/students "$ret/scripts" "$ret/checkpoints/students" "$ret/checkpoints/models"  # models: mount point inside the read-only checkpoints mount
dfiles=(d41_collect.py d41_train.py d53_dagger_job.sh d53_collect.py d53_legpatch.py leg_fault.py d37_eval.py)
cp -n "${dfiles[@]/#/scripts/}" "$ret/scripts/"
for f in "${dfiles[@]}"; do cmp "scripts/$f" "$ret/scripts/$f"; done
[[ -d $ret/checkpoints/students/d39_student ]] || cp -R "$src56/dagger/checkpoints/students/d39_student" "$ret/checkpoints/students/"
cmp "$src56/dagger/checkpoints/students/d39_student/params.pkl" "$ret/checkpoints/students/d39_student/params.pkl"
LOGS=(36 37 38 39 40 41)
for log in "${LOGS[@]}"; do mkdir -p "logs/test_$log"; done
pool() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d54_slot.sh; }
pool 1 "scripts/d58_chain.sh shared"
chains=(); for s in 71 72 73 74 75 76; do chains+=("scripts/d58_chain.sh $s"); done
pool 4 "${chains[@]}" || true
echo "$(date -Iseconds) finished students"
ev=(); for r in 6 1 2 3 4 5; do for log in "${LOGS[@]}"; do ev+=("scripts/d58_job.sh eval dagger_r$r $log"); done; done
pool 4 "${ev[@]}" || true
echo "$(date -Iseconds) finished evals"
date -Iseconds > finished.txt
