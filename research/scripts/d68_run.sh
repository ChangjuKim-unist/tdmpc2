#!/usr/bin/env bash
# Design 68 driver (in /mnt/newssd/cjkim/td/d68/run): fault-free nuisance-DR student records (own68free) and evaluations of
# the two-hypothesis CUSUM guard in the design-49 (cap) and design-62 (leg) roots. All jobs share this root's GPU slots
# (d54_slot.sh, one Isaac job per GPU).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5" D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "$D67_NDR" > ndr.txt; echo "$D66_NUISANCE" > nuisance.txt
cap=/mnt/newssd/cjkim/td/d49/run; leg=/mnt/newssd/cjkim/td/d62/run
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
for r in "$cap" "$leg"; do
    for f in d68_cusum.py d68_eval.py d68_ev_job.sh; do
        cp -n "scripts/$f" "$r/scripts/$f"; cmp "scripts/$f" "$r/scripts/$f" || exit 1
    done
    for f in d67_ndr.py d67_record.py d67_eval.py; do cmp "scripts/$f" "$r/scripts/$f" || exit 1; done
done
sha256sum scripts/d68_* scripts/d67_* > sources.sha256
echo "$(date -Iseconds) design 68 starting"
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
chain() {
    local f=$1 r=$2 l jobs=()
    shift 2
    for l in "$@"; do jobs+=("$r/scripts/d68_ev_job.sh $f record $l"); done
    slot "${jobs[@]}"
    echo "$(date -Iseconds) finished $f records"
    jobs=()
    for l in "$@"; do
        for a in "d68_irg n" "d68_irg 0" "d68_irg_repaired 0" "d68_irg_repaired n"; do jobs+=("$r/scripts/d68_ev_job.sh $f eval $a $l"); done
    done
    slot "${jobs[@]}"
    echo "$(date -Iseconds) finished $f evaluations"
}
chain leg "$leg" 36 37 38 39 40 41 &
chain cap "$cap" 24 25 26 27 28 29 &
wait
echo "$(date -Iseconds) finished jobs"
date -Iseconds > finished.txt
