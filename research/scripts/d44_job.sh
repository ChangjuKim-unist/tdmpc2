#!/usr/bin/env bash
# Design 44 job. Usage: d44_job.sh GPU ident LOG | GPU train ft|mixed LOG | GPU eval ARM LOG
set -euo pipefail
gpu=$1; action=$2
root=$(cd "$(dirname "$0")/.." && pwd)
pilot=/mnt/newssd/cjkim/td/d37/pilot01
dev=/mnt/newssd/cjkim/td/d36/dev11_20261207
sim="$HOME/simdist"
if [[ $action == ident ]]; then
    id=$3
    while [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -gt 350 ]]; do sleep 10; done
    bash "$root/scripts/d37_ident.sh" "$gpu" "$id" > "$root/ident$id.$(date +%s).log" 2>&1
    test -s "$root/id$id/estimate.json"; exit 0
fi
arm=$3; id=$4
case "$action" in
    train) out="$root/train/$id/$arm"; result=training.json; job=(/experiment/d42_train.py "$arm" "$id");;
    eval) out="$root/eval/$id/$arm"; result=planner_eval.json; job=(/experiment/d44_eval.py eval "$arm" "$id");;
    *) exit 2;;
esac
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8
if [[ -s $out/finished.txt && -s $out/$result ]]; then exit 0; fi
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
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$root:/study:ro" -v "$out:/work" \
    -v "$root/id$id:/fault:ro" -v "$dev/cap100_s03.retry1796624000:/slow:ro" -v "$dev/cap100_s06:/fast:ro" \
    -v "$pilot/../../d42/irg01/scripts/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro" \
    -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python "${job[@]}" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/$result"
date -Iseconds > "$out/finished.txt"
