#!/usr/bin/env bash
# Design 53 copy of d41_job.sh: the collect step runs d53_collect.py with the leg fault of D53_LEG.
set -euo pipefail
gpu=$1
kind=$2
arm=$3
r=$4
seed=$5
root=$(cd "$(dirname "$0")/.." && pwd)
src=${D41_SRC:-/mnt/newssd/cjkim/td/d37/pilot01/estimated}
cap=${D41_CAP:-0.3}
sim="$HOME/simdist"
ckpt="$root/checkpoints"
extra=()
case "$kind" in
    prepare)
        out="$root/replay"; result=replay.json
        job=(/experiment/d41_train.py prepare "$(cat "$src/dataset.txt")");;
    collect)
        out="$root/collect/$arm/r$r/$seed"; result=collection.json
        student=d39_student
        if [[ $r -ge 2 && $arm == dagger ]]; then student="d41_dagger_${seed}_r$((r - 1))"; fi  # design 58: previous round
        job=(/experiment/d53_collect.py "$arm" "$r" "$student" --cap "$cap" --world-model "${D41_WM:-d37_final:369920}");;
    fit)
        out="$root/fit/$arm/r$r/$seed"; result=training.json
        extra+=(-v "$ckpt/students:/workspace/simdist/checkpoints/students")
        job=(/experiment/d41_train.py fit "$arm" "$seed" "$r");;
    eval)
        out="$root/eval/b$r/$arm/$seed"; result=planner_eval.json
        student="d41_${arm}_${seed}_r2"
        [[ $arm != initial ]] || student=d39_student
        mode=student_only
        if [[ $arm == teacher ]]; then result=expert_eval.json; mode=default; fi
        job=(/experiment/d37_eval.py estimated "${result%.json}" --actual-alpha 0.4
            --physics-seed "$((5100+r))" --seed-start "$((5000+100*r+1))" --vary-start
            --policy-mode "$mode" --student-name "$student");;
    *) exit 2;;
esac
mkdir -p "$out"
exec 8>"$out/run.lock"
flock -n 8
if [[ -s "$out/finished.txt" && -s "$out/$result" ]]; then exit 0; fi
if [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -gt 350 ]]; then
    echo "GPU $gpu occupied" >&2; exit 1
fi
cache=/mnt/newssd/cjkim/isaac-cache
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    extra+=(-v "$cache/${pair%%:*}:${pair#*:}")
done
docker run --rm --init --gpus "device=$gpu" --shm-size=4g \
    --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled \
    -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e SIMDIST_RL_DIR=/work/rl -e "D53_LEG=$D53_LEG" -e "D53_SEED=${D53_SEED:-0}" -e "D53_ITERS=${D53_ITERS:-240}" \
    -e "D58_QUOTA=${D58_QUOTA:-1024}" -e "D58_STEPS=${D58_STEPS:-1500}" \
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$root:/study:ro" -v "$out:/work" \
    -v "$src/rl:/work/rl:ro" -v "$src/rl_run.txt:/work/rl_run.txt:ro" \
    -v "$src/datasets:/workspace/simdist/datasets:ro" -v "$ckpt:/workspace/simdist/checkpoints:ro" \
    -v "$src/models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python "${job[@]}" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/$result"
date -Iseconds > "$out/finished.txt"
