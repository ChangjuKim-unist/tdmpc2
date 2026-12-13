#!/usr/bin/env bash
# Design 71: collect one short two-speed Go1 identification log (unadapted MPPI, 30 s of walking per speed, at most 6000
# control ticks; a partial log is kept when falls prevent 30 s) with the fault (D53_LEG, --alpha cap) and condition COND
# (n = design-66 nuisances via d66_go1.sh, 0 = none via d54_go1.sh), using the design-66 root's collection scripts.
# Usage: d71_ident_job.sh GPU NAME ALPHA SEED LEGSPEC COND   (output in this root's logs/NAME)
set -uo pipefail
gpu=$1; name=$2; alpha=$3; seed=$4; export D53_LEG=$5; cond=$6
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
        bash "$wrapper" collect "$dest" --alpha "$alpha" --speed "$speed" --seed "$seed" --active-seconds 30 --steps 6000 \
            > "$folder/collect${speed/./}.log" 2>&1 || echo "collection ended early (status $?), partial log kept" >> "$folder/collect${speed/./}.log"
    fi
    if grep -q -E "fail to launch|Cuda context manager error" "$dest/run.log" 2>/dev/null; then echo "PhysX GPU error in $dest" >&2; exit 1; fi
    test -s "$dest/observations.npz" || exit 1
done
printf '%s %s %s %s\n' "$alpha" "$D53_LEG" "${D66_NUISANCE:-none}" "$seed" > "$folder/truth.txt"
date -Iseconds > "$folder/finished.txt"
