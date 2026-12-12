#!/usr/bin/env bash
# Design 67 driver (in /mnt/newssd/cjkim/td/d67/run): nuisance-DR retraining (cap IRG and broad DR) and records/evaluations
# in the design-49 (cap) and design-62 (leg) roots. All jobs share this root's GPU slots (d54_slot.sh, one Isaac job per GPU).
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
    for f in d67_ndr.py d67_record.py d67_eval.py d67_ev_job.sh; do
        cp -n "scripts/$f" "$r/scripts/$f"; cmp "scripts/$f" "$r/scripts/$f" || exit 1
    done
done
sha256sum scripts/d67_* > sources.sha256
echo "$(date -Iseconds) design 67 starting"
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
leg_chain() {
    local jobs=() l
    for l in 36 37 38 39 40 41; do jobs+=("$leg/scripts/d67_ev_job.sh leg record $l"); done
    slot "${jobs[@]}"
    echo "$(date -Iseconds) finished leg records"
    jobs=()
    for l in 36 37 38 39 40 41; do
        jobs+=("$leg/scripts/d67_ev_job.sh leg eval d67_irg n $l" "$leg/scripts/d67_ev_job.sh leg eval d67_irg 0 $l" "$leg/scripts/d67_ev_job.sh leg eval d67_irg_repaired 0 $l")
    done
    slot "${jobs[@]}"
    echo "$(date -Iseconds) finished leg evaluations"
}
cap_chain() {
    slot "scripts/d67_retrain.sh 0.28 0.32 d67_ndr 71 72 73 75 76" "scripts/d67_retrain.sh 0.33 0.37 d67_ndr 74" \
         "scripts/d67_retrain.sh 0.30 1.00 d67_drn 71 72 73 74 75 76"
    echo "$(date -Iseconds) finished retraining"
    local s p jobs=() l
    for p in d67_ndr d67_drn; do for s in 71 72 73 74 75 76; do
        [[ -d $cap/checkpoints/students/${p}_$s ]] || cp -R "checkpoints/students/${p}_$s" "$cap/checkpoints/students/" || return 1
        cmp "checkpoints/students/${p}_$s/params.pkl" "$cap/checkpoints/students/${p}_$s/params.pkl" || return 1
    done; done
    (cd checkpoints/students && sha256sum */params.pkl) > students.sha256
    for l in 24 25 26 27 28 29; do jobs+=("$cap/scripts/d67_ev_job.sh cap record $l"); done
    slot "${jobs[@]}"
    echo "$(date -Iseconds) finished cap records"
    jobs=()
    for l in 24 25 26 27 28 29; do
        for a in "d67_irg n" "d67_irg 0" "d67_irg_repaired 0" "d67_drn n" "d67_drn 0"; do jobs+=("$cap/scripts/d67_ev_job.sh cap eval $a $l"); done
    done
    slot "${jobs[@]}"
    echo "$(date -Iseconds) finished cap evaluations"
}
leg_chain &
cap_chain &
wait
echo "$(date -Iseconds) finished jobs"
date -Iseconds > finished.txt
