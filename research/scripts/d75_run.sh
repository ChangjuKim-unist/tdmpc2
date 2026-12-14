#!/usr/bin/env bash
# Design 75 driver (in /mnt/newssd/cjkim/td/d75/run): 12 calibration walks (settings nominal, cap 0.4, all-joint K_p 0.35;
# conditions n and 0; replicates A and B; 70 s per speed), then identification of the 48 design-71/72 logs (d75_identify.py,
# numpy only, simdist image). Collection job: d74_calib_job.sh (d71_ident_job.sh with 70 s, 10000 ticks).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d75_* scripts/d74_* scripts/d72_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d70_cusum.py > sources.sha256
echo "$(date -Iseconds) design 75 starting"
mkdir -p logs
jobs=()
for c in n 0; do
    for rep in A B; do
        b=$([[ $c == n ]] && echo 7900 || echo 8100); [[ $rep == B ]] && b=$((b + 10))
        jobs+=("scripts/d74_calib_job.sh nom_${c}_$((b + 1)) 1.0 $((b + 1)) ALL:1.0 $c")
        jobs+=("scripts/d74_calib_job.sh cap40_${c}_$((b + 2)) 0.4 $((b + 2)) ALL:1.0 $c")
        jobs+=("scripts/d74_calib_job.sh all35_${c}_$((b + 3)) 1.0 $((b + 3)) ALL:0.35 $c")
    done
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh
echo "$(date -Iseconds) finished calibration walks"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d71/calib:/calib:ro -v /mnt/newssd/cjkim/td/d71/run/logs:/t71:ro \
    -v /mnt/newssd/cjkim/td/d72/run/logs:/t72:ro -w /run simdist:latest \
    python scripts/d75_identify.py /run/logs /calib /run/identification.json /t71 /t72 > identification.txt 2>&1
echo "$(date -Iseconds) finished identification"
date -Iseconds > finished.txt
