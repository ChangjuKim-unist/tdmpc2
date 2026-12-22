#!/usr/bin/env bash
# Design 105: d67_stage.sh with d105_expert.py (the hypothesis mixture of d105_mix and the D62_HOLD option) and its environment.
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
paper=2026-10-01_10-38-36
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
        -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$arm:/work" \
        -v "/mnt/newssd/cjkim/simdist/rl/$paper:/work/rl/$paper:ro" -v "$arm/datasets:/workspace/simdist/datasets" \
        -v "$arm/models:/workspace/simdist/checkpoints/models" -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
        "${mounts[@]}" "$@"
}
log="$arm/$stage.$(date +%s).log"
final=$((4998 + ${D53_ITERS:-240}))  # Design 85: last PPO checkpoint after D53_ITERS iterations from model_4999 (default 5238)
case "$stage" in
    train)
        run -w /work simdist:latest python /experiment/d105_expert.py train > "$log" 2>&1
        model=$(find "$arm/rl" -mindepth 2 -maxdepth 2 -name model_$final.pt | sort | tail -1)
        test -s "$model"
        basename "$(dirname "$model")" > "$arm/rl_run.txt";;
    export)
        run -w /work simdist:latest python /experiment/d105_expert.py export --run "$(cat "$arm/rl_run.txt")" > "$log" 2>&1
        test -s "$arm/rl/$(cat "$arm/rl_run.txt")/policies/policy_$final.pt";;
    record)
        run -w /work simdist:latest python /experiment/d105_expert.py record --run "$(cat "$arm/rl_run.txt")" --iteration $final > "$log" 2>&1
        raw=$(find "$arm/datasets/sim" -name raw_data.hdf5 | sort | tail -1)
        test -s "$raw"
        basename "$(dirname "$raw")" > "$arm/dataset.txt";;
    process)
        data=$(cat "$arm/dataset.txt")
        run -w /work simdist:latest python /workspace/simdist/scripts/process_data.py system=go1 "dataset_name=$data" > "$log" 2>&1
        test -s "$arm/datasets/sim/$data/processed_data_go1_H-25_T-25/dataset_metrics.json";;
    fit)
        docker run --rm --init --gpus "device=$gpu" --shm-size=4g \
            --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
            -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
            -v "$sim:/workspace/simdist:ro" -v "$ckpt:/workspace/simdist/checkpoints:ro" \
            -v "$arm/datasets:/workspace/simdist/datasets:ro" -v "$ckpt/students:/workspace/simdist/checkpoints/students" \
            -w /tmp simdist:latest python /workspace/simdist/scripts/train_student_prior.py --dataset "$(cat "$arm/dataset.txt")" \
            --system go1 --name d39_student --steps 4000 --batch 256 --lr 0.0003 --seed 42 > "$log" 2>&1
        test -s "$ckpt/students/d39_student/params.pkl";;
    *) exit 2;;
esac
date -Iseconds > "$arm/$stage.ok"
