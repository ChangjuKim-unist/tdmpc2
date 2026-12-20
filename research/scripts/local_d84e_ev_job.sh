#!/usr/bin/env bash
# Local (RTX 3060) copy of d84e_ev_job.sh, added 2026-12-20 when gpu1 work was stopped. The test itself is unchanged: same image
# (sha256:89b5f31a...), same simdist code (gpu1 8765239; local b4ad9dc differs only in docs), same go1_paper models (hashes
# checked), same scripts copied from the gpu1 run. Only the host paths differ, and a time limit stops a hung container
# (design 97 hung once at the Isaac start). Usage: D66_NUISANCE=... D84_MEMBERS=... local_d84e_ev_job.sh PREFIX COND CAP UNIT OFFSET
# Run from RUN/scripts. Env: LOCAL_ROOT (default /home/rml/td_local), LIMIT (default 45m).
set -euo pipefail
prefix=$1; cond=$2; cap=$3; unit=$4; off=$5
root=$(cd "$(dirname "$0")/.." && pwd)
L=${LOCAL_ROOT:-/home/rml/td_local}
sim="$HOME/simdist"
env=(-e "D79_CAP=$cap" -e "D81P_OFFSET=$off" -e "D84_MEMBERS=${D84_MEMBERS:?}")
case "$cond" in n) env+=(-e "D66_NUISANCE=${D66_NUISANCE:?}");; 0) env+=(-e D66_NUISANCE=);; *) exit 2;; esac
for m in ${D84_MEMBERS//,/ }; do test -s "$root/checkpoints/students/${m}_$((71 + unit))/params.pkl"; done
mkdir -p "$root/checkpoints/models"
out="$root/eval/$cap/$unit/${prefix}_${cond}_s$off"
mkdir -p "$out"
exec 8>"$out/lock.local"
flock -n 8
if [[ -s $out/finished.txt && -s $out/planner_eval.json ]]; then exit 0; fi
extra=()
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    extra+=(-v "$L/isaac-cache/${pair%%:*}:${pair#*:}")
done
name="td_local_$(date +%s)_$$"
set +e
timeout "${LIMIT:-45m}" docker run --rm --init --name "$name" --gpus device=0 --shm-size=4g --security-opt "seccomp=$L/mnt/seccomp-clone3.json" \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled "${env[@]}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$out:/work" \
    -v "$L/mnt/cap100_s03:/slow:ro" -v "$L/mnt/cap100_s06:/fast:ro" \
    -v "$L/mnt/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro" \
    -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$L/mnt/pilot01_models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python /experiment/d84e_eval.py "$prefix" "$unit" > "$out/run.local.$(date +%s).log" 2>&1
status=$?
set -e
if ((status == 124)); then docker stop "$name" > /dev/null 2>&1 || true; echo "TIMEOUT after ${LIMIT:-45m}: $out" >&2; exit 124; fi
((status == 0)) || exit "$status"
test -s "$out/planner_eval.json"
date -Iseconds > "$out/finished.txt"
