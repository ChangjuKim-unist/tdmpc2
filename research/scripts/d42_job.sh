#!/usr/bin/env bash
set -euo pipefail
gpu=$1
action=$2
arm=$3
id=$4
root=$(cd "$(dirname "$0")/.." && pwd)
pilot=/mnt/newssd/cjkim/td/d37/pilot01
dev=/mnt/newssd/cjkim/td/d36/dev11_20261207
sim="$HOME/simdist"
out="$root/$action/$id/$arm"
mkdir -p "$out"
exec 8>"$out/lock"
flock -x 8
if [[ -s $out/finished.txt ]]; then exit 0; fi
case "$action" in
    validate)
        sub=baseline
        [[ $arm != estimated ]] || sub=estimated
        job=(/experiment/d37_eval.py "$sub" planner_eval --actual-alpha 0.3 --physics-seed "$((6210+id))" --seed-start "$((6200+10*id))" --vary-start)
        result=planner_eval.json;;
    calibrate)
        job=(/experiment/d42_calibrate.py run "$id"); result=estimate.json;;
    replay)
        job=(/experiment/d42_guard.py "$id"); result=guard.json;;
    train)
        job=(/experiment/d42_train.py "$arm" "$id")
        result=training.json;;
    eval)
        job=(/experiment/d42_eval.py "$arm" "$id")
        result=planner_eval.json;;
    *) exit 2;;
esac
exec 7>"$root/gpu$gpu.lock"
flock -x 7
if [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -gt 350 ]]; then echo "GPU busy $gpu"; exit 1; fi
cache=/mnt/newssd/cjkim/isaac-cache
extra=()
if [[ $action == eval ]]; then extra+=(-v "$root/scripts/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro"); fi
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    extra+=(-v "$cache/${pair%%:*}:${pair#*:}")
done
models="$pilot/estimated/models"
[[ $arm != nominal ]] || models="$pilot/nominal/models"
logdir="$pilot/id$id"
if [[ $action == validate || $action == calibrate || $id == 0 ]]; then logdir="$pilot/id12"; fi
docker run --rm --init --gpus "device=$gpu" --shm-size=4g --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled \
    -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$root:/study:ro" -v "$out:/work" \
    -v "$logdir:/fault:ro" -v "$dev/cap100_s03.retry1796624000:/slow:ro" -v "$dev/cap100_s06:/fast:ro" \
    -v "$models:/workspace/simdist/checkpoints/models:ro" -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python "${job[@]}" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/$result"
date -Iseconds > "$out/finished.txt"
