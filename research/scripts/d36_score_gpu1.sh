#!/usr/bin/env bash
# Score completed speed pairs in the same GPU slots as their collection workers.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
gpu=$1
labels=(100 080 060 040)
label=${labels[$gpu]}
worker=$(cat "$root/worker$gpu.pid")
log="$root/worker$gpu.log"
while [[ $(grep -c "^DONE gpu=$gpu " "$log" || true) -lt 2 ]]; do
    if ! kill -0 "$worker" 2>/dev/null; then
        echo "Collection ended before both speeds completed" >&2
        exit 1
    fi
    sleep 20
done
slow=$(sed -n "s/^DONE gpu=$gpu speed=0.3 directory=//p" "$log" | tail -1)
fast=$(sed -n "s/^DONE gpu=$gpu speed=0.6 directory=//p" "$log" | tail -1)
test -s "$slow/summary.json"
test -s "$fast/summary.json"
fit="$root/grid$label"
mkdir "$fit"
docker run --rm --init --gpus "device=$gpu" --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$HOME/simdist:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" \
    -v "$slow/observations.npz:/slow.npz:ro" -v "$fast/observations.npz:/fast.npz:ro" \
    -v "$fit:/fit" simdist:latest python /experiment/d36_grid.py /slow.npz /fast.npz --output /fit/estimate.json
test -s "$fit/estimate.json"
echo "DONE grid $label"
