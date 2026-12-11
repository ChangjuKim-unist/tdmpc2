#!/usr/bin/env bash
# Design 63 driver on gpu1 inside the design-62 root (its GPU slot locks): fault removed mid-trial, 18 torque-cap jobs in the
# design-49 root (design-52 IRG-v7) and 18 one-leg jobs in the design-62 root (IRG-v7c). One Isaac job per GPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
cap=/mnt/newssd/cjkim/td/d49/run
exec 9>d63_driver.lock
flock -n 9
echo "$(date -Iseconds) design 63 starting"
docker image inspect simdist:latest --format '{{.Id}}' > d63_image-id.txt
for f in d63_eval.py d63_cap_job.sh leg_fault.py; do
    cp -n "scripts/$f" "$cap/scripts/$f"
    cmp "scripts/$f" "$cap/scripts/$f"
done
sha256sum scripts/d63_* "$cap"/scripts/d52_eval.py "$cap"/scripts/d51_switch.py > d63_sources.sha256
jobs=()
for log in 24 25 26 27 28 29; do for arm in d63_irg d63_keep d63_dr; do jobs+=("$cap/scripts/d63_cap_job.sh $arm $log"); done; done
for log in 36 37 38 39 40 41; do for arm in d63_irg d63_keep d63_dr; do jobs+=("scripts/d63_leg_job.sh eval $arm $log"); done; done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh || true
echo "$(date -Iseconds) finished evals"
date -Iseconds > d63_finished.txt
