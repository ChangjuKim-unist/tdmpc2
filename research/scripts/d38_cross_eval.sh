#!/usr/bin/env bash
# Run on gpu1 from an experiment folder containing protocol.md and scripts/d37_eval.py.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
actual_cap=${1:-0.3}
case "$actual_cap" in 0.3|0.4) ;; *) exit 2 ;; esac
prior=/mnt/newssd/cjkim/td/d37/pilot01
sim="$HOME/simdist"
cache=/mnt/newssd/cjkim/isaac-cache
image=simdist:latest
cd "$root"
exec 9>.run.lock
flock -n 9

if [[ ! -e started.txt ]]; then
    date -Iseconds > started.txt
    echo "$actual_cap" > actual_cap.txt
    sha256sum protocol.md scripts/d37_eval.py scripts/d38_cross_eval.sh > inputs.sha256
    docker image inspect "$image" --format '{{.Id}}' > image-id.txt
    sha256sum "$sim/scripts/simulate_batch.py" > simulator.sha256
fi
[[ $(cat actual_cap.txt) == "$actual_cap" ]]
sha256sum -c inputs.sha256
sha256sum -c simulator.sha256
[[ $(docker image inspect "$image" --format '{{.Id}}') == "$(cat image-id.txt)" ]]

cache_mounts=()
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    cache_mounts+=(-v "$cache/${pair%%:*}:${pair#*:}")
done

for label in estimated oracle; do
    arm="$prior/$label"
    run=$(cat "$arm/rl_run.txt")
    mkdir -p "$root/$label"
    if [[ ! -e "$root/$label/checkpoints.sha256" ]]; then
        (
            cd "$arm"
            sha256sum "rl/$run/model_5238.pt" "rl/$run/policies/policy_5238.pt"
            find models/d37_final -type f -print0 | sort -z | xargs -0 sha256sum
        ) > "$root/$label/checkpoints.sha256"
    fi
    (cd "$arm" && sha256sum --quiet -c "$root/$label/checkpoints.sha256")
done

run_trial() {
    local gpu=$1 label=$2 stage=$3
    local arm="$prior/$label" out="$root/$label"
    if [[ -s "$out/$stage.ok" && -s "$out/$stage.json" ]]; then return; fi
    if [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) -gt 350 ]]; then
        echo "GPU $gpu already occupied" >&2
        return 1
    fi
    docker run --rm --init --gpus "device=$gpu" --shm-size=4g \
        --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
        -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled \
        -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
        -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e SIMDIST_RL_DIR=/work/rl \
        -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$out:/work" \
        -v "$arm/rl:/work/rl:ro" -v "$arm/rl_run.txt:/work/rl_run.txt:ro" \
        -v "$arm/models:/workspace/simdist/checkpoints/models:ro" \
        -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
        "${cache_mounts[@]}" -w /work "$image" python /experiment/d37_eval.py "$label" "$stage" --actual-alpha "$actual_cap" || return 1
    test -s "$out/$stage.json" || return 1
    date -Iseconds > "$out/$stage.ok"
}
pids=()
logged_trial() {
    run_trial "$1" "$2" "$3" > "$2/$3.$(date +%s).log" 2>&1
}
labels=(estimated oracle)
if [[ $# -eq 3 ]]; then
    # Two devices for this cap when two caps are being replayed concurrently.
    for label in "${labels[@]}"; do
        gpu=$2
        shift
        (logged_trial "$gpu" "$label" expert_eval && logged_trial "$gpu" "$label" planner_eval) &
        pids+=("$!")
    done
else
    gpu=0
    for label in "${labels[@]}"; do
        for stage in planner_eval expert_eval; do
            logged_trial "$gpu" "$label" "$stage" &
            pids+=("$!")
            gpu=$((gpu+1))
        done
    done
fi
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status == 0 )); then date -Iseconds > finished.txt; fi
exit "$status"
