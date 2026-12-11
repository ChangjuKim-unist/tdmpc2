#!/usr/bin/env bash
# Design 66 driver on gpu1: sim-to-real nuisances (D66_NUISANCE) on the two hardware faults. Part A: 10 identification logs in this
# root (4 nominal, 3 torque cap 30%, 3 FL K_p = 0). Part B: 24 torque-cap evals in the design-49 root and 24 leg evals in the
# design-62 root (IRG, FT, fallback, DR). One Isaac job per GPU (this root's slot locks; run after design 64 has finished).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
cap=/mnt/newssd/cjkim/td/d49/run
leg=/mnt/newssd/cjkim/td/d62/run
exec 9>driver.lock
flock -n 9
test -s /mnt/newssd/cjkim/td/d64/run/finished.txt
echo "$(date -Iseconds) design 66 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
for f in d66_eval.py d66_cap_job.sh d66_nuisance.py; do cp -n "scripts/$f" "$cap/scripts/$f"; cmp "scripts/$f" "$cap/scripts/$f"; done
test -s "$leg/d65_finished.txt" || test -s /mnt/newssd/cjkim/td/d64/run/d65_finished.txt
for f in d66_eval.py d66_leg_job.sh d66_nuisance.py; do cp -n "scripts/$f" "$leg/scripts/$f"; cmp "scripts/$f" "$leg/scripts/$f"; done
sha256sum scripts/*.py scripts/*.sh > sources.sha256
export D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "$D66_NUISANCE" > nuisance.txt
mkdir -p logs
jobs=()
for s in 6501 6502 6503 6504; do jobs+=("scripts/d66_ident.sh nominal_$s 1.0 $s ALL:1.0"); done
for s in 6511 6512 6513; do jobs+=("scripts/d66_ident.sh cap30_$s 0.3 $s ALL:1.0"); done
for s in 6521 6522 6523; do jobs+=("scripts/d66_ident.sh legFL0_$s 1.0 $s FL:0"); done
for log in 24 25 26 27 28 29; do for arm in d66_irg d66_ft d66_fallback d66_dr; do jobs+=("$cap/scripts/d66_cap_job.sh $arm $log"); done; done
for log in 36 37 38 39 40 41; do for arm in d66_irg d66_ft d66_fallback d66_dr; do jobs+=("$leg/scripts/d66_leg_job.sh eval $arm $log"); done; done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh || true
echo "$(date -Iseconds) finished jobs"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d46/run/logs:/cal46:ro -v /mnt/newssd/cjkim/td/d55/run/calibration.json:/cal55.json:ro \
    -v /mnt/newssd/cjkim/td/d64/run:/d64:ro -w /run simdist:latest \
    python scripts/d66_identify.py /run/logs --cal46 /cal46 --cal55 /cal55.json --cal64 /d64/calibration.json --output /run/identification.json | tee identification.txt
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d54/run:/d54:ro -v /mnt/newssd/cjkim/td/d55/run:/d55:ro -v /mnt/newssd/cjkim/td/d64/run:/d64:ro \
    -w /run simdist:latest python scripts/d66_signature.py /run/logs --d54 /d54 --d55 /d55 --d64 /d64 --output /run/signature.json | tee signature.txt
date -Iseconds > finished.txt
