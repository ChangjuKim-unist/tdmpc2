#!/usr/bin/env bash
# Design 60 driver on gpu1: two IRG-v7c teachers act and the FL U(0, 0.10) students act alone on logs 36-41 (18 evaluations,
# one Isaac job per GPU).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
d59=/mnt/newssd/cjkim/td/d59/run
exec 9>driver.lock
flock -n 9
echo "$(date -Iseconds) design 60 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students
for s in 71 74; do
    [[ -d checkpoints/students/d59_ndr_$s ]] || cp -R "$d59/checkpoints/students/d59_ndr_$s" checkpoints/students/
    cmp "$d59/checkpoints/students/d59_ndr_$s/params.pkl" "checkpoints/students/d59_ndr_$s/params.pkl"
done
LOGS=(36 37 38 39 40 41)
for log in "${LOGS[@]}"; do mkdir -p "logs/test_$log"; done
pool() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d54_slot.sh; }
jobs=(); for arm in teacher_FL005 student_FL005 teacher_FL000; do for log in "${LOGS[@]}"; do jobs+=("scripts/d60_job.sh eval $arm $log"); done; done
pool 4 "${jobs[@]}" || true
echo "$(date -Iseconds) finished evals"
date -Iseconds > finished.txt
