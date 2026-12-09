#!/usr/bin/env bash
# Design 48: distill a world model from one expert's rollouts with design 37's recipe (all heads, 1,000 updates from go1_paper).
# Usage: d48_distill.sh GPU ARM   (ARM irg|dr; the driver copies the expert dataset to wm_ARM/datasets first)
set -euo pipefail
gpu=$1; name=$2
root=$(cd "$(dirname "$0")/.." && pwd)
arm="$root/wm_$name"
mkdir -p "$arm/models"
exec 8>"$arm/distill.lock"
flock 8
if [[ -s "$arm/distill.ok" ]]; then exit 0; fi
while [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -gt 350 ]]; do sleep 10; done
sim="$HOME/simdist"
docker run --rm --init --gpus "device=$gpu" --shm-size=4g \
    --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -v "$sim:/workspace/simdist:ro" -v "$arm/datasets:/workspace/simdist/datasets" \
    -v "$arm/models:/workspace/simdist/checkpoints/models" -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    -w /tmp simdist:latest python /workspace/simdist/scripts/finetune_model.py system=go1 loss=world_model heads=all \
    checkpoint.resume_checkpoint=go1_paper run_name=d37_final "data.dataset_name=$(cat "$arm/dataset.txt")" \
    training.seed=42 training.max_steps=1000 training.batch_size=64 training.warmup_steps=100 \
    training.learning_rate=0.00002 training.end_learning_rate=0.000002 training.decay_steps=1000 \
    training.training_data_ratio=0.98 training.eval_interval=1000000 data.num_train_workers=2 data.num_test_workers=1 \
    > "$arm/distill.$(date +%s).log" 2>&1
test -s "$arm/models/d37_final/369920/default/manifest.ocdbt"
date -Iseconds > "$arm/distill.ok"
