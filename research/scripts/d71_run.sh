#!/usr/bin/env bash
# Design 71 driver (in /mnt/newssd/cjkim/td/d71/run): 24 short identification logs (fault-free, torque cap 30%, FL K_p 0,
# RR K_p 0; three seeds each; with and without the design-66 nuisances), then joint-residual identification (d71_identify.py,
# numpy only, in the simdist image) against the design-46/49, 55 and 64 calibration logs.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d71_* scripts/d70_pilot.py > sources.sha256
echo "$(date -Iseconds) design 71 starting"
mkdir -p logs
jobs=()
for c in n 0; do
    b=$([[ $c == n ]] && echo 7100 || echo 7200)
    for i in 1 2 3; do
        jobs+=("scripts/d71_ident_job.sh nominal_${c}_$((b + i)) 1.0 $((b + i)) ALL:1.0 $c")
        jobs+=("scripts/d71_ident_job.sh cap30_${c}_$((b + 10 + i)) 0.3 $((b + 10 + i)) ALL:1.0 $c")
        jobs+=("scripts/d71_ident_job.sh legFL0_${c}_$((b + 20 + i)) 1.0 $((b + 20 + i)) FL:0 $c")
        jobs+=("scripts/d71_ident_job.sh legRR0_${c}_$((b + 30 + i)) 1.0 $((b + 30 + i)) RR:0 $c")
    done
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh
echo "$(date -Iseconds) finished collections"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d71/calib:/calib:ro -w /run simdist:latest \
    python scripts/d71_identify.py /calib /run/logs /run/identification.json > identification.txt 2>&1
echo "$(date -Iseconds) finished identification"
date -Iseconds > finished.txt
