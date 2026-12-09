#!/usr/bin/env bash
# Design 50 job. Usage: d50_job.sh GPU eval ARM LOG (nominal_mppi mounts the nominal world model)
set -euo pipefail
gpu=$1; action=$2; arm=$3; id=$4
root=$(cd "$(dirname "$0")/.." && pwd)
pilot=/mnt/newssd/cjkim/td/d37/pilot01
dev=/mnt/newssd/cjkim/td/d36/dev11_20261207
sim="$HOME/simdist"
case "$action" in
    train) out="$root/train/$id/$arm"; result=training.json; job=(/experiment/d42_train.py "$arm" "$id");;
    eval) out="$root/eval/$id/$arm"; result=planner_eval.json; job=(/experiment/d50_eval.py "$arm" "$id");;
    *) exit 2;;
esac
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8
if [[ -s $out/finished.txt && -s $out/$result ]]; then exit 0; fi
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
    -v "$root/logs/test_$id:/fault:ro" -v "$dev/cap100_s03.retry1796624000:/slow:ro" -v "$dev/cap100_s06:/fast:ro" \
    -v "$pilot/../../d42/irg01/scripts/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro" \
    -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python "${job[@]}" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/$result"
date -Iseconds > "$out/finished.txt"
