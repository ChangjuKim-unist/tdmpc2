#!/usr/bin/env bash
# Design 54: collect one two-speed Go1 log with the one-leg fault of D53_LEG (unadapted MPPI, nominal cap), then identify it (d54_grid.py).
# Usage: D53_LEG=FL:0 d54_ident.sh GPU NAME SEED   (output in $root/logs/NAME)
set -euo pipefail
gpu=$1; name=$2; seed=$3; alpha=1.0; : "${D53_LEG:?}"
root=$(cd "$(dirname "$0")/.." && pwd)
export GPU="$gpu" CACHE_DIR=/mnt/newssd/cjkim/isaac-cache SIMDIST_SECCOMP="$HOME/simdist-docker/seccomp-clone3.json"
folder="$root/logs/$name"
mkdir -p "$folder"
exec 7>"$folder/lock"
flock -n 7
if [[ -s "$folder/estimate.json" ]]; then exit 0; fi
for speed in 0.3 0.6; do
    dest="$folder/s${speed/./}"
    if [[ ! -s "$dest/summary.json" ]]; then
        if [[ -e "$dest" ]]; then mv "$dest" "$dest.incomplete$(date +%s)"; fi
        bash "$root/scripts/d54_go1.sh" collect "$dest" --alpha "$alpha" --speed "$speed" --seed "$seed" --active-seconds 150 --steps 40000 \
            > "$folder/collect${speed/./}.log" 2>&1
    fi
done
# Two simulators on one GPU produced PhysX kernel-launch failures (execution record, 2026-12-08); reject any such log.
if grep -l -E "fail to launch|Cuda context manager error" "$folder"/s0*/run.log; then
    echo "PhysX GPU error in $folder" >&2; exit 1
fi
docker run --rm --init --gpus "device=$gpu" --security-opt "seccomp=$SIMDIST_SECCOMP" \
    -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$HOME/simdist:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" \
    -v "$folder/s03/observations.npz:/slow.npz:ro" -v "$folder/s06/observations.npz:/fast.npz:ro" \
    -v "$folder:/fit" -w /experiment simdist:latest python /experiment/d54_grid.py /slow.npz /fast.npz --output /fit/estimate.json \
    > "$folder/score.log" 2>&1
test -s "$folder/estimate.json"
printf '%s %s\n' "$D53_LEG" "$seed" > "$folder/truth.txt"
