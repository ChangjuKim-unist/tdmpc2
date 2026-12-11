#!/usr/bin/env bash
# Design 66: collect one two-speed Go1 log with the fault (D53_LEG, --alpha cap) and the nuisances of D66_NUISANCE (unadapted MPPI),
# then score it with both identification grids: the torque cap grid (d46_grid.py) and the two-family K_p grid (d64_grid.py).
# Usage: D66_NUISANCE=... d66_ident.sh GPU NAME ALPHA SEED LEGSPEC   (LEGSPEC e.g. FL:0 or ALL:1.0 = no K_p fault; output in $root/logs/NAME)
set -euo pipefail
gpu=$1; name=$2; alpha=$3; seed=$4; export D53_LEG=$5; : "${D66_NUISANCE:?}"
root=$(cd "$(dirname "$0")/.." && pwd)
export GPU="$gpu" CACHE_DIR=/mnt/newssd/cjkim/isaac-cache SIMDIST_SECCOMP="$HOME/simdist-docker/seccomp-clone3.json"
folder="$root/logs/$name"
mkdir -p "$folder"
exec 7>"$folder/lock"
flock -n 7
if [[ -s "$folder/estimate_cap.json" && -s "$folder/estimate_kp.json" ]]; then exit 0; fi
for speed in 0.3 0.6; do
    dest="$folder/s${speed/./}"
    if [[ ! -s "$dest/summary.json" ]]; then
        if [[ -e "$dest" ]]; then mv "$dest" "$dest.incomplete$(date +%s)"; fi
        bash "$root/scripts/d66_go1.sh" collect "$dest" --alpha "$alpha" --speed "$speed" --seed "$seed" --active-seconds 150 --steps 40000 \
            > "$folder/collect${speed/./}.log" 2>&1
    fi
done
if grep -l -E "fail to launch|Cuda context manager error" "$folder"/s0*/run.log; then
    echo "PhysX GPU error in $folder" >&2; exit 1
fi
for grid in d46_grid:cap d64_grid:kp; do
    docker run --rm --init --gpus "device=$gpu" --security-opt "seccomp=$SIMDIST_SECCOMP" \
        -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$HOME/simdist:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" \
        -v "$folder/s03/observations.npz:/slow.npz:ro" -v "$folder/s06/observations.npz:/fast.npz:ro" \
        -v "$folder:/fit" -w /experiment simdist:latest python "/experiment/${grid%%:*}.py" /slow.npz /fast.npz --output "/fit/estimate_${grid##*:}.json" \
        > "$folder/score_${grid##*:}.log" 2>&1
done
test -s "$folder/estimate_cap.json" && test -s "$folder/estimate_kp.json"
printf '%s %s %s %s\n' "$alpha" "$D53_LEG" "$D66_NUISANCE" "$seed" > "$folder/truth.txt"
