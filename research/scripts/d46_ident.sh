#!/usr/bin/env bash
# Design 46: collect one two-speed Go1 log at a known cap with the unadapted MPPI, then score it on the extended grid.
# Usage: d46_ident.sh GPU NAME ALPHA SEED   (output in $root/logs/NAME)
set -euo pipefail
gpu=$1; name=$2; alpha=$3; seed=$4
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
        bash "$root/scripts/d36_go1.sh" collect "$dest" --alpha "$alpha" --speed "$speed" --seed "$seed" --active-seconds 150 \
            > "$folder/collect${speed/./}.log" 2>&1
    fi
done
docker run --rm --init --gpus "device=$gpu" --security-opt "seccomp=$SIMDIST_SECCOMP" \
    -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$HOME/simdist:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" \
    -v "$folder/s03/observations.npz:/slow.npz:ro" -v "$folder/s06/observations.npz:/fast.npz:ro" \
    -v "$folder:/fit" -w /experiment simdist:latest python /experiment/d46_grid.py /slow.npz /fast.npz --output /fit/estimate.json \
    > "$folder/score.log" 2>&1
test -s "$folder/estimate.json"
printf '%s %s\n' "$alpha" "$seed" > "$folder/truth.txt"
