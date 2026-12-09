#!/usr/bin/env bash
# Design 51 driver on gpu1, run inside the design-49 root (same logs, FT mixed dynamics, narrow-DR students, starts, seeds).
# IRG-v6 at actual 30% and 100%, consensus fallback alone at 100%. One Isaac job per GPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>d51_driver.lock
flock -n 9
test -s d50_finished.txt
echo "$(date -Iseconds) design 51 starting"
docker image inspect simdist:latest --format '{{.Id}}' > d51_image-id.txt
sha256sum scripts/*.py scripts/*.sh > d51_sources.sha256
(cd checkpoints/students && sha256sum -c ../../students.sha256 --quiet)  # design-49 students unchanged
slot() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d46_slot.sh "$n"; }
jobs=()
for log in 24 25 26 27 28 29; do for arm in irg6_repaired irg6 fallback_repaired; do jobs+=("scripts/d51_job.sh eval $arm $log"); done; done
slot 4 "${jobs[@]}"
date -Iseconds > d51_finished.txt
