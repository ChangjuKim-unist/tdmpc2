#!/usr/bin/env bash
# Design 79 driver (in /mnt/newssd/cjkim/td/d79/run, scripts = design-67 run scripts + d79_*): nuisance-DR cap retraining
# (d67_retrain.sh, unchanged pipeline and budget) at four ranges, students 71-76 each, then every student alone at actual cap
# 0.37 (judged) and 0.43 (secondary) with and without the design-66 nuisances. W = the design-67 broad students d67_drn_71..76.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5" D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "$D67_NDR" > ndr.txt; echo "$D66_NUISANCE" > nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d79_* scripts/d67_* scripts/d52_eval.py scripts/d37_eval.py scripts/d66_nuisance.py > sources.sha256
echo "$(date -Iseconds) design 79 starting"
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
S="71 72 73 74 75 76"
slot "scripts/d67_retrain.sh 0.23 0.27 d79_e $S" "scripts/d67_retrain.sh 0.23 0.40 d79_b $S" \
     "scripts/d67_retrain.sh 0.35 0.39 d79_t $S" "scripts/d67_retrain.sh 0.39 0.43 d79_o $S"
echo "$(date -Iseconds) finished retraining"
src=/mnt/newssd/cjkim/td/d67/run/checkpoints/students
for s in $S; do
    [[ -d checkpoints/students/d67_drn_$s ]] || cp -R "$src/d67_drn_$s" checkpoints/students/
    cmp "$src/d67_drn_$s/params.pkl" "checkpoints/students/d67_drn_$s/params.pkl" || exit 1
done
for p in d79_e d79_b d79_t d79_o; do for s in $S; do test -s "checkpoints/students/${p}_$s/params.pkl" || exit 1; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
jobs=()
for cap in 0.37 0.43; do for c in n 0; do for p in d79_t d79_b d79_e d79_o d67_drn; do for u in 0 1 2 3 4 5; do
    jobs+=("scripts/d79_ev_job.sh $p $c $cap $u")
done; done; done; done
slot "${jobs[@]}"
echo "$(date -Iseconds) finished evaluations"
docker run --rm -v "$root:/run" -w /run/scripts simdist:latest python d79_report.py /run /run/report > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
