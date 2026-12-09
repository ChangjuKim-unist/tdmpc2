#!/usr/bin/env bash
# Design 50 driver on gpu1, run inside the design-49 root (same fault logs, FT mixed dynamics, starts and seeds).
# Trains FT (fault-only) dynamics on logs 24-29, then evaluates the four T1 comparators at actual cap 30% and one IRG-v5 rerun.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>d50_driver.lock
flock -n 9
test -s finished.txt  # design 49 done
echo "$(date -Iseconds) design 50 starting"
LOGS=(24 25 26 27 28 29)
docker image inspect simdist:latest --format '{{.Id}}' > d50_image-id.txt
sha256sum scripts/*.py scripts/*.sh > d50_sources.sha256
slot() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d46_slot.sh "$n"; }
src=/mnt/newssd/cjkim/td/d44/irg3/checkpoints/students
for name in d43_nom_71 d43_nom_72 d43_nom_73; do
    [[ -d checkpoints/students/$name ]] || cp -R "$src/$name" checkpoints/students/
    cmp "$src/$name/params.pkl" "checkpoints/students/$name/params.pkl"
done
jobs=()
for log in "${LOGS[@]}"; do jobs+=("scripts/d46_job.sh train ft $log"); done
slot 4 "${jobs[@]}"
echo "$(date -Iseconds) finished FT dynamics"
jobs=("scripts/d50_job.sh eval irg5_rerun 24")
for log in "${LOGS[@]}"; do for arm in ft fallback nominal_student nominal_mppi; do jobs+=("scripts/d50_job.sh eval $arm $log"); done; done
slot 4 "${jobs[@]}"
date -Iseconds > d50_finished.txt
