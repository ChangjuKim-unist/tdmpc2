#!/usr/bin/env bash
# Design 92: d79_ev_job.sh for a teacher acting alone (d92_teacher_eval.py). TEACHER_DR = the teacher's dr folder (rl, rl_run.txt).
# Output eval/CAP/UNIT/NAME_COND. Usage: D66_NUISANCE=... d92_ev_job.sh GPU NAME TEACHER_DR ITER COND CAP UNIT
set -euo pipefail
gpu=$1; prefix=$2; tdr=$3; iter=$4; cond=$5; cap=$6; unit=$7
root=$(cd "$(dirname "$0")/.." && pwd)
pilot=/mnt/newssd/cjkim/td/d37/pilot01
dev=/mnt/newssd/cjkim/td/d36/dev11_20261207
sim="$HOME/simdist"
env=(-e "D79_CAP=$cap" -e SIMDIST_RL_DIR=/rl -e "D57_RUN=$(cat "$tdr/rl_run.txt")" -e "D57_ITER=$iter")
case "$cond" in n) env+=(-e "D66_NUISANCE=${D66_NUISANCE:?}");; 0) env+=(-e D66_NUISANCE=);; *) exit 2;; esac
test -s "$tdr/rl/$(cat "$tdr/rl_run.txt")/model_$iter.pt"
mkdir -p "$root/checkpoints/models"  # mount point for the read-only world-model mount
out="$root/eval/$cap/$unit/${prefix}_$cond"
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8
if [[ -s $out/finished.txt && -s $out/planner_eval.json ]]; then exit 0; fi
extra=(-v "$tdr/rl:/rl:ro")
cache=/mnt/newssd/cjkim/isaac-cache
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    extra+=(-v "$cache/${pair%%:*}:${pair#*:}")
done
docker run --rm --init --gpus "device=$gpu" --shm-size=4g --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled "${env[@]}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$out:/work" \
    -v "$dev/cap100_s03.retry1796624000:/slow:ro" -v "$dev/cap100_s06:/fast:ro" \
    -v "$pilot/../../d42/irg01/scripts/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro" \
    -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$pilot/estimated/models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python /experiment/d92_teacher_eval.py "$prefix" "$unit" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/planner_eval.json"
date -Iseconds > "$out/finished.txt"
