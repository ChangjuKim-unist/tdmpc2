#!/usr/bin/env bash
# Design 66 job, one-leg fault (copy of d63_leg_job.sh, inside the design-62 root): deployed systems under D66_NUISANCE (IRG kappa from the design-65 records, own65).
# Usage: D66_NUISANCE=... d66_leg_job.sh GPU eval ARM LOG
set -euo pipefail
gpu=$1; action=$2
root=$(cd "$(dirname "$0")/.." && pwd)
pilot=/mnt/newssd/cjkim/td/d37/pilot01
dev=/mnt/newssd/cjkim/td/d36/dev11_20261207
sim="$HOME/simdist"
env=(); extra_rl=()
case "$action" in
    record)
        id=$3; out="$root/own/$id"; result=s06/observations.npz
        read -r leg k < <(python3 -c "import json,sys; e=json.load(open(sys.argv[1])); assert e['accepted']; print(e['estimated_leg'], e['estimated_k'])" "$root/logs/test_$id/estimate.json")
        env=(-e "D53_LEG=$leg:$k")
        job=(/experiment/d54_record.py "d62_ndr_$((71 + id - 36))" 1.0 "$((7000 + id))");;
    eval) arm=$3; id=$4; out="$root/eval/$id/$arm"; result=planner_eval.json; job=(/experiment/d66_eval.py "$arm" "$id")
        case "$arm" in
            teacher_FL000|teacher_FL005|teacher_dr) teacher="$root/$arm"; iter=5998;;
            d66_irg|d66_ft|d66_fallback|d66_dr) teacher=;;
            *) exit 2;;
        esac
        if [[ -n $teacher ]]; then
            env=(-e SIMDIST_RL_DIR=/rl -e "D57_RUN=$(cat "$teacher/dr/rl_run.txt")" -e "D57_ITER=$iter")
            extra_rl=(-v "$teacher/dr/rl:/rl:ro")
        fi;;
    *) exit 2;;
esac
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8
if [[ -s $out/finished.txt && -s $out/$result ]]; then exit 0; fi
models="$pilot/estimated/models"
[[ ${arm:-} != nominal_mppi ]] || models="$pilot/nominal/models"
own=()
if [[ $action == eval && -d $root/own/$id ]]; then own=(-v "$root/own65/$id:/own:ro"); fi
extra=("${extra_rl[@]}")
cache=/mnt/newssd/cjkim/isaac-cache
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    extra+=(-v "$cache/${pair%%:*}:${pair#*:}")
done
docker run --rm --init --gpus "device=$gpu" --shm-size=4g --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled "${env[@]}" \
    -e D66_FAULT=leg -e "D66_NUISANCE=${D66_NUISANCE:?}" -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$root:/study:ro" -v "$out:/work" \
    -v "$root/logs/test_$id:/fault:ro" "${own[@]}" -v "$dev/cap100_s03.retry1796624000:/slow:ro" -v "$dev/cap100_s06:/fast:ro" \
    -v "$pilot/../../d42/irg01/scripts/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro" \
    -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python "${job[@]}" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/$result"
date -Iseconds > "$out/finished.txt"
