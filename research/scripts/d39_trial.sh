#!/usr/bin/env bash
# One GPU, six paired simulated Go1 trials, or one fit using the saved rollout.
set -euo pipefail
gpu=$1
arm=$2
cap=$3
mode=$4
block=$5
case "$arm" in estimated|oracle|nominal) ;; *) exit 2;; esac
case "$cap" in 0.3|0.4) ;; *) exit 2;; esac
case "$block" in 1|2|3|4|5) ;; *) exit 2;; esac
case "$mode" in expert|default|prior_only|prior_init|student_only|student_planner|fit) ;; *) exit 2;; esac
root=$(cd "$(dirname "$0")/.." && pwd)
source_dir=/mnt/newssd/cjkim/td/d37/pilot01/$arm
sim="$HOME/simdist"
cache=/mnt/newssd/cjkim/isaac-cache
out="$root/b$block/cap${cap/./}/$arm/$mode"
ckpt="$root/checkpoints"
if [[ $block == 4 || $block == 5 ]]; then ckpt="$root/by_arm/$arm/checkpoints"; fi
mkdir -p "$out" "$ckpt/models" "$ckpt/students"
exec 8>"$out/run.lock"
flock -n 8
if [[ -s "$out/finished.txt" ]]; then exit 0; fi
if [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -gt 350 ]]; then
    echo "GPU $gpu is occupied" >&2
    exit 1
fi
extra=()
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    extra+=(-v "$cache/${pair%%:*}:${pair#*:}")
done
if [[ $mode == fit ]]; then
    extra+=(-v "$source_dir/datasets:/workspace/simdist/datasets:ro"
            -v "$ckpt/students:/workspace/simdist/checkpoints/students")
    job=(/workspace/simdist/scripts/train_student_prior.py --dataset "$(cat "$source_dir/dataset.txt")"
         --system go1 --name d39_student --steps 4000 --batch 256 --lr 0.0003 --seed 42)
else
    stage=planner_eval
    control="$mode"
    if [[ $mode == expert ]]; then stage=expert_eval; control=default; fi
    job=(/experiment/d37_eval.py "$arm" "$stage" --actual-alpha "$cap" --physics-seed "$((3100+block))"
         --seed-start "$((100*block+1))" --policy-mode "$control")
    if [[ $block == 4 || $block == 5 ]]; then job+=(--vary-start); fi
fi
docker run --rm --init --gpus "device=$gpu" --shm-size=4g \
    --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled \
    -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e SIMDIST_RL_DIR=/work/rl \
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$out:/work" \
    -v "$source_dir/rl:/work/rl:ro" -v "$source_dir/rl_run.txt:/work/rl_run.txt:ro" \
    -v "$ckpt:/workspace/simdist/checkpoints:ro" \
    -v "$source_dir/models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python "${job[@]}" > "$out/run.$(date +%s).log" 2>&1
if [[ $mode == fit ]]; then
    test -s "$ckpt/students/d39_student/params.pkl"
    (cd "$ckpt/students/d39_student" && sha256sum config.json params.pkl scaler_params.json) > "$out/student.sha256"
else
    test -s "$out/$stage.json"
fi
date -Iseconds > "$out/finished.txt"
