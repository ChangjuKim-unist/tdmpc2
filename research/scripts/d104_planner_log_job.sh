#!/usr/bin/env bash
# Design 104: d94_log_job.sh (planner walk, speeds 0.3/0.6 m/s, SECONDS per speed) with the fault as a 7th argument LEG (D53_LEG,
# e.g. FL:0, RR:0; default ALL:1.0 = no leg fault). Usage: d104_planner_log_job.sh GPU NAME ALPHA SEED COND SECONDS [LEG]
set -uo pipefail
gpu=$1; name=$2; alpha=$3; seed=$4; cond=$5; sec=$6; export D53_LEG=${7:-ALL:1.0}
root=$(cd "$(dirname "$0")/.." && pwd)
src=/mnt/newssd/cjkim/td/d66/run/scripts
export GPU="$gpu" CACHE_DIR=/mnt/newssd/cjkim/isaac-cache SIMDIST_SECCOMP="$HOME/simdist-docker/seccomp-clone3.json"
case "$cond" in
    n) export D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"; wrapper=$src/d66_go1.sh;;
    0) unset D66_NUISANCE; wrapper=$src/d54_go1.sh;;
    *) exit 2;;
esac
folder="$root/logs/$name"
mkdir -p "$folder"
exec 7>"$folder/lock"
flock -n 7 || exit 1
if [[ -s "$folder/finished.txt" ]]; then exit 0; fi
for speed in 0.3 0.6; do
    dest="$folder/s${speed/./}"
    if [[ ! -s "$dest/observations.npz" ]]; then
        if [[ -e "$dest" ]]; then mv "$dest" "$dest.incomplete$(date +%s)"; fi
        bash "$wrapper" collect "$dest" --alpha "$alpha" --speed "$speed" --seed "$seed" --active-seconds "$sec" --steps 6000 \
            > "$folder/collect${speed/./}.log" 2>&1 || echo "collection ended early (status $?), partial log kept" >> "$folder/collect${speed/./}.log"
    fi
    if grep -q -E "fail to launch|Cuda context manager error" "$dest/run.log" 2>/dev/null; then echo "PhysX GPU error in $dest" >&2; exit 1; fi
    test -s "$dest/observations.npz" || exit 1
done
printf '%s %s %s %s %s\n' "$alpha" "$D53_LEG" "${D66_NUISANCE:-none}" "$seed" "$sec" > "$folder/truth.txt"
date -Iseconds > "$folder/finished.txt"
