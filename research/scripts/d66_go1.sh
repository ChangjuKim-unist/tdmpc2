#!/usr/bin/env bash
# Design 66 copy of d54_go1.sh: the collect step also applies the nuisances of D66_NUISANCE (d66_collect_log.py).
# One independent Go1 log per invocation. Paths on the host need not match container paths.
set -euo pipefail
if [[ $# -lt 2 || ( $1 != smoke && $1 != collect && $1 != probe ) ]]; then
    echo "Usage: bash $0 {smoke|collect} NEW_OUTPUT_DIR [--alpha 0.6 --speed 0.3 --seed 11 --active-seconds S --steps N]" >&2
    echo "       bash $0 probe COMPLETED_OUTPUT_DIR" >&2
    exit 2
fi
mode=$1
out=$2
shift 2
scripts=$(cd "$(dirname "$0")" && pwd)
simdist=$(realpath "${SIMDIST_DIR:-$HOME/simdist}")
cache=${CACHE_DIR:-$HOME/docker/isaac-sim}
image=${SIMDIST_IMAGE:-simdist:latest}
test -f "$simdist/scripts/simulate_batch.py"
test -f "$simdist/checkpoints/models/go1_paper/368920/default/manifest.ocdbt"
runtime=()
if [[ -n ${SIMDIST_SECCOMP:-} ]]; then
    test -r "$SIMDIST_SECCOMP"
    runtime+=(--security-opt "seccomp=$SIMDIST_SECCOMP")
fi
if [[ $mode == probe ]]; then
    test "$#" -eq 0
    test -s "$out/summary.json"
    out=$(realpath "$out")
    exec docker run --rm --init "${runtime[@]}" --gpus "device=${GPU:-0}" -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
        -e PYTHONDONTWRITEBYTECODE=1 -v "$simdist:/workspace/simdist:ro" -v "$scripts:/experiment:ro" \
        -v "$out/observations.npz:/observations.npz:ro" "$image" python /experiment/d36_probe.py /observations.npz
fi
mkdir -p "$(dirname "$out")"
mkdir "$out"  # An incomplete run is preserved. Retries use a new directory.
out=$(realpath "$out")
docker image inspect --format '{{.Id}}' "$image" > "$out/image-id.txt"
git -C "$simdist" rev-parse HEAD > "$out/simdist-version.txt"
git -C "$simdist" status --porcelain --untracked-files=no >> "$out/simdist-version.txt"
mounts=()
for entry in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    src="$cache/${entry%%:*}"
    if [[ -d $src ]]; then mounts+=(-v "$src:${entry#*:}"); fi
done
docker run --rm --init "${runtime[@]}" --gpus "device=${GPU:-0}" --shm-size=2g \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e "D53_LEG=${D53_LEG:?}" -e "D66_NUISANCE=${D66_NUISANCE:?}" \
    -v "$simdist:/workspace/simdist:ro" -v "$scripts:/experiment:ro" \
    -v "$out:/output" "${mounts[@]}" -w /output "$image" \
    python /experiment/d66_collect_log.py "$mode" "$@" 2>&1 | tee "$out/run.log"
test -s "$out/summary.json"
