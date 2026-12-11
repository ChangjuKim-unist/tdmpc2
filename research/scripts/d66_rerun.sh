#!/usr/bin/env bash
# Design 66 follow-up driver: after d66_run.sh has finished its pool (waits on driver.lock), rerun the identification logs
# whose first collection failed the no-delay target check (fixed by d66_validate.py), then score them (identify, signature).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock 9
echo "$(date -Iseconds) design 66 rerun starting"
sha256sum scripts/d66_validate.py scripts/d66_collect_log.py > rerun_sources.sha256
export D66_NUISANCE="$(cat nuisance.txt)"
jobs=()
for s in 6501 6502 6503 6504; do jobs+=("scripts/d66_ident.sh nominal_$s 1.0 $s ALL:1.0"); done
for s in 6511 6512 6513; do jobs+=("scripts/d66_ident.sh cap30_$s 0.3 $s ALL:1.0"); done
for s in 6521 6522 6523; do jobs+=("scripts/d66_ident.sh legFL0_$s 1.0 $s FL:0"); done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh || true
echo "$(date -Iseconds) finished identification logs"
set -e
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d46/run/logs:/cal46:ro -v /mnt/newssd/cjkim/td/d55/run/calibration.json:/cal55.json:ro \
    -v /mnt/newssd/cjkim/td/d64/run:/d64:ro -w /run simdist:latest \
    python scripts/d66_identify.py /run/logs --cal46 /cal46 --cal55 /cal55.json --cal64 /d64/calibration.json --output /run/identification.json | tee identification.txt
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d54/run:/d54:ro -v /mnt/newssd/cjkim/td/d55/run:/d55:ro -v /mnt/newssd/cjkim/td/d64/run:/d64:ro \
    -w /run simdist:latest python scripts/d66_signature.py /run/logs --d54 /d54 --d55 /d55 --d64 /d64 --output /run/signature.json | tee signature.txt
date -Iseconds > finished.txt
