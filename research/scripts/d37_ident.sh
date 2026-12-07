#!/usr/bin/env bash
set -euo pipefail
gpu=$1
seed=$2
root=$(cd "$(dirname "$0")/.." && pwd)
export GPU="$gpu" CACHE_DIR=/mnt/newssd/cjkim/isaac-cache SIMDIST_SECCOMP="$HOME/simdist-docker/seccomp-clone3.json"
prior=/mnt/newssd/cjkim/td/d36/dev11_20261207/scripts
folder="$root/id$seed"
mkdir -p "$folder"
for speed in 0.3 0.6; do
    dest="$folder/s${speed/./}"
    if [[ ! -s "$dest/summary.json" ]]; then
        bash "$prior/d36_go1.sh" collect "$dest" --alpha 0.4 --speed "$speed" --seed "$seed" --active-seconds 150
    fi
done
docker run --rm --init --gpus "device=$gpu" --security-opt "seccomp=$SIMDIST_SECCOMP" \
    -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$HOME/simdist:/workspace/simdist:ro" -v "$prior:/experiment:ro" \
    -v "$folder/s03/observations.npz:/slow.npz:ro" -v "$folder/s06/observations.npz:/fast.npz:ro" \
    -v "$folder:/fit" simdist:latest python /experiment/d36_grid.py /slow.npz /fast.npz --output /fit/estimate.json
test -s "$folder/estimate.json"
