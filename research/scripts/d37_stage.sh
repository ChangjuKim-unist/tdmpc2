#!/usr/bin/env bash
set -euo pipefail
gpu=$1
label=$2
stage=$3
root=$(cd "$(dirname "$0")/.." && pwd)
case "$label" in
    nominal) alpha=1.0 ;;
    oracle|baseline) alpha=0.4 ;;
    estimated) alpha=0.3 ;;
    *) exit 2 ;;
esac
arm="$root/$label"
mkdir -p "$arm"/{rl,datasets/sim,models}
exec 8>"$arm/$stage.lock"
flock 8
if [[ -s "$arm/$stage.ok" ]]; then exit 0; fi
sim="$HOME/simdist"
paper=2026-10-01_10-38-36
cache=/mnt/newssd/cjkim/isaac-cache
cache_mounts=()
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    cache_mounts+=(-v "$cache/${pair%%:*}:${pair#*:}")
done
run() {
    docker run --rm --init --gpus "device=$gpu" --shm-size=4g \
        --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
        -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled \
        -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
        -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e SIMDIST_RL_DIR=/work/rl \
        -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$arm:/work" \
        -v "/mnt/newssd/cjkim/simdist/rl/$paper:/work/rl/$paper:ro" -v "$arm/datasets:/workspace/simdist/datasets" \
        -v "$arm/models:/workspace/simdist/checkpoints/models" -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
        "${cache_mounts[@]}" -w /work simdist:latest python "$@"
}
case "$stage" in
    train)
        run /experiment/d37_expert.py train "$alpha"
        model=$(find "$arm/rl" -mindepth 2 -maxdepth 2 -name model_5238.pt | sort | tail -1)
        test -s "$model"
        basename "$(dirname "$model")" > "$arm/rl_run.txt"
        ;;
    export)
        run_name=$(cat "$arm/rl_run.txt")
        run /experiment/d37_expert.py export "$alpha" --run "$run_name"
        test -s "$arm/rl/$run_name/policies/policy_5238.pt"
        test -s "$arm/rl/$run_name/critics/critic_5238.pt"
        ;;
    record)
        run /experiment/d37_expert.py record "$alpha" --run "$(cat "$arm/rl_run.txt")" --iteration 5238
        raw=$(find "$arm/datasets/sim" -name raw_data.hdf5 | sort | tail -1)
        test -s "$raw"
        basename "$(dirname "$raw")" > "$arm/dataset.txt"
        ;;
    process)
        data=$(cat "$arm/dataset.txt")
        run /workspace/simdist/scripts/process_data.py system=go1 "dataset_name=$data"
        test -s "$arm/datasets/sim/$data/processed_data_go1_H-25_T-25/dataset_metrics.json"
        ;;
    distill)
        run /workspace/simdist/scripts/finetune_model.py system=go1 loss=world_model heads=all \
            checkpoint.resume_checkpoint=go1_paper run_name=d37_final "data.dataset_name=$(cat "$arm/dataset.txt")" \
            training.seed=42 training.max_steps=1000 training.batch_size=64 training.warmup_steps=100 \
            training.learning_rate=0.00002 training.end_learning_rate=0.000002 training.decay_steps=1000 \
            training.training_data_ratio=0.98 training.eval_interval=1000000 data.num_train_workers=2 data.num_test_workers=1
        test -s "$arm/models/d37_final/369920/default/manifest.ocdbt"
        ;;
    expert_eval|planner_eval)
        run /experiment/d37_eval.py "$label" "$stage"
        test -s "$arm/$stage.json"
        ;;
    *) exit 2 ;;
esac
date -Iseconds > "$arm/$stage.ok"
