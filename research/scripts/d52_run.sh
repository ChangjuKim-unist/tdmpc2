#!/usr/bin/env bash
# Design 52 driver on gpu1 inside the design-49 root: student's own records at the estimated cap, then IRG-v7 evals.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>d52_driver.lock
flock -n 9
test -s d51_finished.txt
echo "$(date -Iseconds) design 52 starting"
docker image inspect simdist:latest --format '{{.Id}}' > d52_image-id.txt
sha256sum scripts/*.py scripts/*.sh > d52_sources.sha256
(cd checkpoints/students && sha256sum -c ../../students.sha256 --quiet)
slot() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d46_slot.sh "$n"; }
LOGS=(24 25 26 27 28 29)
jobs=()
for log in "${LOGS[@]}"; do jobs+=("scripts/d52_job.sh record $log"); done
slot 4 "${jobs[@]}"
echo "$(date -Iseconds) finished own records"
jobs=()
for log in "${LOGS[@]}"; do for arm in irg7 irg7_repaired; do jobs+=("scripts/d52_job.sh eval $arm $log"); done; done
slot 4 "${jobs[@]}"
date -Iseconds > d52_finished.txt
