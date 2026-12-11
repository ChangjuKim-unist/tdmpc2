#!/usr/bin/env bash
# Design 65 driver on gpu1, run from the design-64 root (its GPU slot locks serve both pools): twelve own records with start
# variation and six seeds (six students each in the design-64 and design-62 roots), then 24 IRG-v7c evaluations with the new
# kappa (true fault and fault-free, six logs, two faults). One Isaac job per GPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
leg=/mnt/newssd/cjkim/td/d62/run
exec 9>d65_driver.lock
flock -n 9
echo "$(date -Iseconds) design 65 starting"
docker image inspect simdist:latest --format '{{.Id}}' > d65_image-id.txt
for f in d65_record.py d65_eval.py d65_job.sh; do
    cp -n "scripts/$f" "$leg/scripts/$f"
    cmp "scripts/$f" "$leg/scripts/$f"
done
sha256sum scripts/d65_* scripts/d54_switch.py scripts/d54_eval.py scripts/d64_eval.py "$leg"/scripts/d62_eval.py > d65_sources.sha256
pool() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh || true; }
jobs=()
for log in 42 43 44 45 46 47; do jobs+=("$root/scripts/d65_job.sh uniform record $log"); done
for log in 36 37 38 39 40 41; do jobs+=("$leg/scripts/d65_job.sh leg record $log"); done
pool "${jobs[@]}"
echo "$(date -Iseconds) finished records"
jobs=()
for arm in d65_irg d65_irg_repaired; do
    for log in 42 43 44 45 46 47; do jobs+=("$root/scripts/d65_job.sh uniform eval $arm $log"); done
    for log in 36 37 38 39 40 41; do jobs+=("$leg/scripts/d65_job.sh leg eval $arm $log"); done
done
pool "${jobs[@]}"
echo "$(date -Iseconds) finished evals"
date -Iseconds > d65_finished.txt
