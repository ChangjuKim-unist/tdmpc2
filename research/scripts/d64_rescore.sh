#!/usr/bin/env bash
# Design 64 diagnostic: score a design-54 one-leg log (FL K_p = 0) with the two-family candidates (d64_grid.py).
# Usage: d64_rescore.sh GPU LOG   (output in $root/logs/leg_LOG/estimate.json)
set -euo pipefail
gpu=$1; log=$2
root=$(cd "$(dirname "$0")/.." && pwd)
src=/mnt/newssd/cjkim/td/d54/run/logs/test_$log
folder="$root/logs/leg_$log"
mkdir -p "$folder"
if [[ -s $folder/estimate.json ]]; then exit 0; fi
docker run --rm --init --gpus "device=$gpu" --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$HOME/simdist:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" \
    -v "$src/s03/observations.npz:/slow.npz:ro" -v "$src/s06/observations.npz:/fast.npz:ro" \
    -v "$folder:/fit" -w /experiment simdist:latest python /experiment/d64_grid.py /slow.npz /fast.npz --output /fit/estimate.json \
    > "$folder/score.log" 2>&1
test -s "$folder/estimate.json"
