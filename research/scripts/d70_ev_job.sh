#!/usr/bin/env bash
# Design 70 evaluation job (from d69_ev_job.sh; cap only, joint-residual guard, D70_LOG passed), run from the scripts/ of the design-49 root (FAULT=cap, logs 24-29) or the design-62
# root (FAULT=leg, logs 36-41). record: the student's own walking under nuisance DR (D67_NDR) and NO fault into own68free/LOG.
# eval: ARM (d70_irg, d70_irg_repaired) under COND n or 0 into eval/LOG/ARM_COND, CUSUM from own67/LOG and own68free/LOG.
# Usage: D67_NDR=... d68_ev_job.sh GPU FAULT record LOG | D66_NUISANCE=... d68_ev_job.sh GPU FAULT eval ARM COND LOG
set -euo pipefail
gpu=$1; fault=$2; action=$3
root=$(cd "$(dirname "$0")/.." && pwd)
pilot=/mnt/newssd/cjkim/td/d37/pilot01
dev=/mnt/newssd/cjkim/td/d36/dev11_20261207
sim="$HOME/simdist"
env=(-e "D67_FAULT=$fault")
case "$fault" in cap|leg) ;; *) exit 2;; esac
case "$action" in
    record)
        id=$4; out="$root/own68free/$id"; env+=(-e "D67_NDR=${D67_NDR:?}")
        if [[ $fault == cap ]]; then
            result=s06/observations.npz
            read -r cap < <(python3 - "$root/calibration.json" "$id" <<'PY'
import json, sys
r = {x["name"]: x for x in json.load(open(sys.argv[1]))["test"]}[f"test_{sys.argv[2]}"]
assert r["accepted"]
print(f"{r['retrain_cap']:.2f}")
PY
)
            job=(/experiment/d67_record.py cap "d67_ndr_$((71 + id - 24))" 1.0 "$((7100 + id))")
        else
            result=s06_$(((7600 + id) * 10 + 5))/observations.npz
            read -r leg k < <(python3 -c "import json,sys; e=json.load(open(sys.argv[1])); assert e['accepted']; print(e['estimated_leg'], e['estimated_k'])" "$root/logs/test_$id/estimate.json")
            env+=(-e "D53_LEG=$leg:1")
            job=(/experiment/d67_record.py leg "d62_ndr_$((71 + id - 36))" "$((7600 + id))")
        fi;;
    eval)
        arm=$4; cond=$5; id=$6; out="$root/eval/$id/${arm}_$cond"; result=planner_eval.json
        case "$cond" in n) env+=(-e "D66_NUISANCE=${D66_NUISANCE:?}");; 0) env+=(-e D66_NUISANCE=);; *) exit 2;; esac
        job=(/experiment/d70_eval.py "$arm" "$id"); env+=(-e "D70_LOG=$id")
        test -s "$root/own67/$id/finished.txt"; test -s "$root/own68free/$id/finished.txt";;
    *) exit 2;;
esac
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8
if [[ -s $out/finished.txt && -s $out/$result ]]; then exit 0; fi
own=()
if [[ $action == eval ]]; then own=(-v "$root/own67/$id:/own:ro" -v "$root/own68free/$id:/own_free:ro"); fi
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
    -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$pilot/estimated/models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python "${job[@]}" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/$result"
date -Iseconds > "$out/finished.txt"
