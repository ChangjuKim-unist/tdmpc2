#!/usr/bin/env bash
# Design 52 job. Usage: d52_job.sh GPU record LOG | GPU eval ARM LOG
set -euo pipefail
gpu=$1; action=$2
root=$(cd "$(dirname "$0")/.." && pwd)
pilot=/mnt/newssd/cjkim/td/d37/pilot01
dev=/mnt/newssd/cjkim/td/d36/dev11_20261207
sim="$HOME/simdist"
case "$action" in
    record)
        id=$3; out="$root/own/$id"; result=s06/observations.npz
        read -r name cap < <(python3 - "$root/calibration.json" "$id" <<'PY'
import json, sys
r = {x["name"]: x for x in json.load(open(sys.argv[1]))["test"]}[f"test_{sys.argv[2]}"]
assert r["accepted"]
print(f"d49_ndr_{71 + int(sys.argv[2]) - 24}", f"{r['retrain_cap']:.2f}")
PY
)
        job=(/experiment/d52_record.py "$name" "$cap" "$((7000 + id))");;
    eval) arm=$3; id=$4; out="$root/eval/$id/$arm"; result=planner_eval.json; job=(/experiment/d52_eval.py "$arm" "$id");;
    *) exit 2;;
esac
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8
if [[ -s $out/finished.txt && -s $out/$result ]]; then exit 0; fi
own=()
[[ $action != eval ]] || own=(-v "$root/own/$id:/own:ro")
extra=()
cache=/mnt/newssd/cjkim/isaac-cache
for pair in 'cache/kit:/isaac-sim/kit/cache' 'cache/ov:/root/.cache/ov' 'cache/glcache:/root/.cache/nvidia/GLCache' 'cache/computecache:/root/.nv/ComputeCache' 'data:/root/.local/share/ov/data'; do
    extra+=(-v "$cache/${pair%%:*}:${pair#*:}")
done
docker run --rm --init --gpus "device=$gpu" --shm-size=4g --security-opt "seccomp=$HOME/simdist-docker/seccomp-clone3.json" \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONUNBUFFERED=1 -e WANDB_MODE=disabled \
    -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$root:/study:ro" -v "$out:/work" \
    -v "$root/logs/test_$id:/fault:ro" "${own[@]}" -v "$dev/cap100_s03.retry1796624000:/slow:ro" -v "$dev/cap100_s06:/fast:ro" \
    -v "$pilot/../../d42/irg01/scripts/mppi_batch.py:/workspace/simdist/simdist/control/mppi_batch.py:ro" \
    -v "$root/checkpoints:/workspace/simdist/checkpoints:ro" -v "$pilot/estimated/models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python "${job[@]}" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/$result"
date -Iseconds > "$out/finished.txt"
