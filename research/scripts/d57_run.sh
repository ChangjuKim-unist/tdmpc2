#!/usr/bin/env bash
# Design 57 driver on gpu1: three PPO teachers under the design-54 protocol on logs 36-41 (18 evaluations, one Isaac job per GPU).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
echo "$(date -Iseconds) design 57 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students
LOGS=(36 37 38 39 40 41)
for log in "${LOGS[@]}"; do mkdir -p "logs/test_$log"; done
pool() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d54_slot.sh; }
jobs=(); for arm in teacher_orc240 teacher_orc1000 teacher_dr1000; do for log in "${LOGS[@]}"; do jobs+=("scripts/d57_job.sh eval $arm $log"); done; done
pool 4 "${jobs[@]}" || true
echo "$(date -Iseconds) finished evals"
date -Iseconds > finished.txt
