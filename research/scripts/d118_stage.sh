#!/usr/bin/env bash
# Design 118: d105_stage.sh (train, export only) with d118_expert.py: PPO resumed from a design-107 teacher run (D118_FROM = that
# teacher's dr folder, read-only; its rl_run.txt names the run, D118_START its last iteration, default 5998) and the bank resets of
# d118_reset.py (D118_BANK = bank file, mounted read-only at /banks; D118_SHARE, D118_SEED). Final iteration D118_START - 1 + D53_ITERS.
set -euo pipefail
gpu=$1; stage=$2
root=$(cd "$(dirname "$0")/.." && pwd)
arm="$root/dr"
ckpt="$root/dagger/checkpoints"
mkdir -p "$arm"/{rl,datasets/sim,models} "$ckpt/models" "$ckpt/students"
exec 8>"$arm/$stage.lock"
flock 8
if [[ -s "$arm/$stage.ok" ]]; then exit 0; fi
while [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -gt 350 ]]; do sleep 10; done
sim="$HOME/simdist"
from=${D118_FROM:?}; frun=$(cat "$from/rl_run.txt"); start=${D118_START:-5998}
test -s "$from/rl/$frun/model_$start.pt"
bank=${D118_BANK:?}; test -s "$bank"
cache=/mnt/newssd/cjkim/isaac-cache
mounts=()
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    mounts+=(-v "$cache/${pair%%:*}:${pair#*:}")
done
run() {
    docker run --rm --init --gpus "device=$gpu" --shm-size=4g \
        --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
        -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled \
        -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
        -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e SIMDIST_RL_DIR=/work/rl -e "D45_RANGE=${D45_RANGE:-0.3,1.0}" -e "D67_NDR=${D67_NDR:?}" -e "D81_PPO_SEED=${D81_PPO_SEED:-1}" -e "D53_ITERS=${D53_ITERS:-240}" -e "D105_PLEG=${D105_PLEG:?}" -e "D105_KLEG=${D105_KLEG:?}" -e "D105_SEED=${D105_SEED:?}" -e "D62_HOLD=${D62_HOLD:-0}" -e "D105_LEGS=${D105_LEGS:-}" \
        -e "D118_LOAD=$frun model_$start.pt" -e "D118_BANK=/banks/$(basename "$bank")" -e "D118_SHARE=${D118_SHARE:-0.5}" -e "D118_SEED=${D118_SEED:-118}" \
        -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$arm:/work" \
        -v "$from/rl/$frun:/work/rl/$frun:ro" -v "$(dirname "$bank"):/banks:ro" -v "$arm/datasets:/workspace/simdist/datasets" \
        -v "$arm/models:/workspace/simdist/checkpoints/models" -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
        "${mounts[@]}" "$@"
}
log="$arm/$stage.$(date +%s).log"
final=$((start - 1 + ${D53_ITERS:?}))
case "$stage" in
    train)
        run -w /work simdist:latest python /experiment/d118_expert.py train > "$log" 2>&1
        model=$(find "$arm/rl" -mindepth 2 -maxdepth 2 -name model_$final.pt | sort | tail -1)
        test -s "$model"
        basename "$(dirname "$model")" > "$arm/rl_run.txt";;
    export)
        run -w /work simdist:latest python /experiment/d118_expert.py export --run "$(cat "$arm/rl_run.txt")" > "$log" 2>&1
        test -s "$arm/rl/$(cat "$arm/rl_run.txt")/policies/policy_$final.pt";;
    *) exit 2;;
esac
date -Iseconds > "$arm/$stage.ok"
