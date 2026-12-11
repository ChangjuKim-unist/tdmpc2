#!/usr/bin/env bash
# Design 65 job (from d64_job.sh / d62_job.sh), run from the scripts/ of the design-64 root (FAULT=uniform, logs 42-47) or
# the design-62 root (FAULT=leg, logs 36-41): own records with start variation and six seeds (own65/LOG), and IRG-v7c
# evaluations with kappa from them (eval/LOG/d65_irg[_repaired]).
# Usage: d65_job.sh GPU FAULT record LOG | GPU FAULT eval ARM LOG
set -euo pipefail
gpu=$1; fault=$2; action=$3
root=$(cd "$(dirname "$0")/.." && pwd)
pilot=/mnt/newssd/cjkim/td/d37/pilot01
dev=/mnt/newssd/cjkim/td/d36/dev11_20261207
sim="$HOME/simdist"
case "$fault" in
    uniform) first=42; prefix=d64_ndr_; env=(-e "D64_LOGS=$(tr -s ' \n' ',' < "$root/test_logs.txt" | sed 's/,$//')" -e "D64_TRUE=$(cat "$root/severity.txt")");;
    leg) first=36; prefix=d62_ndr_; env=();;
    *) exit 2;;
esac
env+=(-e "D65_FAULT=$fault")
case "$action" in
    record)
        id=$4; out="$root/own65/$id"; result=s06_$(((7500 + id) * 10 + 5))/observations.npz
        read -r leg k < <(python3 -c "import json,sys; e=json.load(open(sys.argv[1])); assert e['accepted']; print(e['estimated_leg'], e['estimated_k'])" "$root/logs/test_$id/estimate.json")
        env+=(-e "D53_LEG=$leg:$k")
        job=(/experiment/d65_record.py "$prefix$((71 + id - first))" "$((7500 + id))");;
    eval)
        arm=$4; id=$5; out="$root/eval/$id/$arm"; result=planner_eval.json; job=(/experiment/d65_eval.py "$arm" "$id")
        [[ $arm == d65_irg || $arm == d65_irg_repaired ]] || exit 2
        test -s "$root/own65/$id/finished.txt";;
    *) exit 2;;
esac
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8
if [[ -s $out/finished.txt && -s $out/$result ]]; then exit 0; fi
models="$pilot/estimated/models"
own=()
if [[ $action == eval ]]; then own=(-v "$root/own65/$id:/own:ro"); fi
extra=()
cache=/mnt/newssd/cjkim/isaac-cache
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    extra+=(-v "$cache/${pair%%:*}:${pair#*:}")
done
docker run --rm --init --gpus "device=$gpu" --shm-size=4g --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled "${env[@]}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$root:/study:ro" -v "$out:/work" \
    -v "$root/logs/test_$id:/fault:ro" "${own[@]}" -v "$dev/cap100_s03.retry1796624000:/slow:ro" -v "$dev/cap100_s06:/fast:ro" \
    -v "$pilot/../../d42/irg01/scripts/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro" \
    -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python "${job[@]}" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/$result"
date -Iseconds > "$out/finished.txt"
