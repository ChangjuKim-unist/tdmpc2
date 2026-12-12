#!/usr/bin/env bash
# Design 69 driver (in /mnt/newssd/cjkim/td/d69/run): evaluations of the clipped CUSUM guard (records from designs 67 and 68) of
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
    for f in d69_cusum.py d69_eval.py d69_ev_job.sh; do
        cp -n "scripts/$f" "$r/scripts/$f"; cmp "scripts/$f" "$r/scripts/$f" || exit 1
    done
    for f in d67_ndr.py d67_record.py d67_eval.py d68_cusum.py; do cmp "scripts/$f" "$r/scripts/$f" || exit 1; done
done
sha256sum scripts/d69_* scripts/d68_* scripts/d67_* > sources.sha256
echo "$(date -Iseconds) design 69 starting"
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
chain() {
    local f=$1 r=$2 l jobs=()
    shift 2
    for l in "$@"; do test -s "$r/own68free/$l/finished.txt" || return 1; done
    for l in "$@"; do
        for a in "d69_irg n" "d69_irg 0" "d69_irg_repaired 0" "d69_irg_repaired n"; do jobs+=("$r/scripts/d69_ev_job.sh $f eval $a $l"); done
    done
    slot "${jobs[@]}"
    echo "$(date -Iseconds) finished $f evaluations"
}
chain leg "$leg" 36 37 38 39 40 41 &
chain cap "$cap" 24 25 26 27 28 29 &
wait
echo "$(date -Iseconds) finished jobs"
date -Iseconds > finished.txt
