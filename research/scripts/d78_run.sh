#!/usr/bin/env bash
# Design 78 driver (in /mnt/newssd/cjkim/td/d78/run): 36 short identification logs with new off-grid faults (design-71 collection
# job, seeds 84xx with the design-66 nuisances, 85xx without), then identification (d78_identify.py: two-stage, numpy only, simdist image)
# with the target-robot calibration walks of designs 74 and 75.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d78_* scripts/d77_identify.py scripts/d75_identify.py scripts/d74_identify.py scripts/d72_identify.py scripts/d71_* scripts/d70_pilot.py > sources.sha256
echo "$(date -Iseconds) design 78 starting"
mkdir -p logs
jobs=()
for c in n 0; do
    b=$([[ $c == n ]] && echo 8400 || echo 8500)
    for i in 1 2 3; do
        jobs+=("scripts/d71_ident_job.sh nominal_${c}_$((b + i)) 1.0 $((b + i)) ALL:1.0 $c")
        jobs+=("scripts/d71_ident_job.sh cap37_${c}_$((b + 10 + i)) 0.37 $((b + 10 + i)) ALL:1.0 $c")
        jobs+=("scripts/d71_ident_job.sh cap43_${c}_$((b + 20 + i)) 0.43 $((b + 20 + i)) ALL:1.0 $c")
        jobs+=("scripts/d71_ident_job.sh legFL15_${c}_$((b + 30 + i)) 1.0 $((b + 30 + i)) FL:0.15 $c")
        jobs+=("scripts/d71_ident_job.sh legRR35_${c}_$((b + 40 + i)) 1.0 $((b + 40 + i)) RR:0.35 $c")
        jobs+=("scripts/d71_ident_job.sh all45_${c}_$((b + 50 + i)) 1.0 $((b + 50 + i)) ALL:0.45 $c")
    done
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh
echo "$(date -Iseconds) finished collections"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d74/run/logs:/c74:ro \
    -v /mnt/newssd/cjkim/td/d75/run/logs:/c75:ro -w /run simdist:latest \
    python scripts/d78_identify.py /c74 /c75 /run/identification.json /run/logs > identification.txt 2>&1
echo "$(date -Iseconds) finished identification"
date -Iseconds > finished.txt
