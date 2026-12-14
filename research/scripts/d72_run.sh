#!/usr/bin/env bash
# Design 72 driver (in /mnt/newssd/cjkim/td/d72/run).
# Part S: 24 fresh short identification logs (design-71 collection job, new seeds 73xx with the design-66 nuisances, 74xx
#   without), then sequential joint-residual identification (d72_identify.py, numpy only, in the simdist image).
# Part L: leg-fault evaluations of the joint-residual CUSUM guard (d72_eval.py) in the design-62 root, logs 36-41, four arms.
# All jobs share this root's four GPU slots (one Isaac job per GPU).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5" D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "$D67_NDR" > ndr.txt; echo "$D66_NUISANCE" > nuisance.txt
leg=/mnt/newssd/cjkim/td/d62/run
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
for f in d72_cusum.py d72_eval.py d72_ev_job.sh d72_joint_model.json; do
    cp -n "scripts/$f" "$leg/scripts/$f"; cmp "scripts/$f" "$leg/scripts/$f" || exit 1
done
for f in d67_eval.py d68_cusum.py d69_cusum.py d65_eval.py d54_switch.py; do cmp "scripts/$f" "$leg/scripts/$f" || exit 1; done
sha256sum scripts/d72_* scripts/d71_* scripts/d70_pilot.py scripts/d69_* scripts/d68_* scripts/d67_* > sources.sha256
echo "$(date -Iseconds) design 72 starting"
mkdir -p logs
jobs=()
for c in n 0; do
    b=$([[ $c == n ]] && echo 7300 || echo 7400)
    for i in 1 2 3; do
        jobs+=("scripts/d71_ident_job.sh nominal_${c}_$((b + i)) 1.0 $((b + i)) ALL:1.0 $c")
        jobs+=("scripts/d71_ident_job.sh cap30_${c}_$((b + 10 + i)) 0.3 $((b + 10 + i)) ALL:1.0 $c")
        jobs+=("scripts/d71_ident_job.sh legFL0_${c}_$((b + 20 + i)) 1.0 $((b + 20 + i)) FL:0 $c")
        jobs+=("scripts/d71_ident_job.sh legRR0_${c}_$((b + 30 + i)) 1.0 $((b + 30 + i)) RR:0 $c")
    done
done
for l in 36 37 38 39 40 41; do
    test -s "$leg/own67/$l/finished.txt" && test -s "$leg/own68free/$l/finished.txt" || exit 1
    for a in "d72_irg n" "d72_irg 0" "d72_irg_repaired 0" "d72_irg_repaired n"; do jobs+=("$leg/scripts/d72_ev_job.sh leg eval $a $l"); done
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh
echo "$(date -Iseconds) finished collections and leg evaluations"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d71/calib:/calib:ro -w /run simdist:latest \
    python scripts/d72_identify.py /calib /run/logs /run/identification.json > identification.txt 2>&1
echo "$(date -Iseconds) finished identification"
date -Iseconds > finished.txt
