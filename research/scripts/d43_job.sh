#!/usr/bin/env bash
# Design 43 job. Usage: d43_job.sh GPU eval ARM LOG | GPU validate baseline|student BLOCK LOG
set -euo pipefail
gpu=$1; action=$2; arm=$3
root=$(cd "$(dirname "$0")/.." && pwd)
pilot=/mnt/newssd/cjkim/td/d37/pilot01
d42=/mnt/newssd/cjkim/td/d42/irg01
sim="$HOME/simdist"
if [[ $action == eval ]]; then id=$4; out="$root/eval/$id/$arm"; args=(eval "$arm" "$id")
elif [[ $action == validate ]]; then block=$4; id=$5; out="$root/validate/b$block/$arm"
    [[ $arm == baseline ]] || out="$out$id"
    args=(validate "$arm" "$block" "$id")
else exit 2; fi
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8
if [[ -s $out/finished.txt && -s $out/planner_eval.json ]]; then exit 0; fi
if [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -gt 350 ]]; then echo "GPU busy $gpu" >&2; exit 1; fi
models="$pilot/estimated/models"
[[ $arm != nominal_mppi ]] || models="$pilot/nominal/models"
extra=()
cache=/mnt/newssd/cjkim/isaac-cache
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    extra+=(-v "$cache/${pair%%:*}:${pair#*:}")
done
docker run --rm --init --gpus "device=$gpu" --shm-size=4g --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled \
    -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$root:/study:ro" -v "$d42/train:/study/train:ro" -v "$out:/work" \
    -v "$pilot/id$id:/fault:ro" \
    -v "$d42/scripts/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro" \
    -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$models:/workspace/simdist/checkpoints/models:ro" -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python /experiment/d43_eval.py "${args[@]}" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/planner_eval.json"
date -Iseconds > "$out/finished.txt"
