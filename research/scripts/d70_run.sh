#!/usr/bin/env bash
# Design 70 driver (in /mnt/newssd/cjkim/td/d70/run): cap-fault evaluations of the joint-residual CUSUM guard in the
# design-49 root (records from designs 67 and 68, joint models d70_joint_models.json). Leg is not rerun (design 69 stands).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5" D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "$D67_NDR" > ndr.txt; echo "$D66_NUISANCE" > nuisance.txt
cap=/mnt/newssd/cjkim/td/d49/run
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
for f in d70_cusum.py d70_eval.py d70_ev_job.sh d70_joint_models.json d70_pilot.py; do
    cp -n "scripts/$f" "$cap/scripts/$f"; cmp "scripts/$f" "$cap/scripts/$f" || exit 1
done
for f in d67_ndr.py d67_record.py d67_eval.py d68_cusum.py d69_cusum.py; do cmp "scripts/$f" "$cap/scripts/$f" || exit 1; done
sha256sum scripts/d70_* scripts/d69_* scripts/d68_* scripts/d67_* > sources.sha256
echo "$(date -Iseconds) design 70 starting"
jobs=()
for l in 24 25 26 27 28 29; do
    test -s "$cap/own68free/$l/finished.txt" || exit 1
    for a in "d70_irg n" "d70_irg 0" "d70_irg_repaired 0" "d70_irg_repaired n"; do jobs+=("$cap/scripts/d70_ev_job.sh cap eval $a $l"); done
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh
echo "$(date -Iseconds) finished cap evaluations"
date -Iseconds > finished.txt
