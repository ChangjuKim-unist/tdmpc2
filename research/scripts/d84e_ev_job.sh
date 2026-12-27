#!/usr/bin/env bash
# Design 84 (seed ensemble): d81p_ev_job.sh for d84e_eval.py; NAME names the ensemble, D84_MEMBERS lists the member prefixes
# (each needs checkpoints/students/MEMBER_{71+UNIT}). Output eval/CAP/UNIT/NAME_COND_sOFFSET.
# Design 79 evaluation job (run from scripts/ of the design-79 root): student PREFIX_{71+UNIT} alone at actual cap CAP under
# COND n (design-66 nuisances, D66_NUISANCE) or 0 (none) into eval/CAP/UNIT/PREFIX_COND. Mounts as d67_ev_job.sh (eval) without
# the fault log and kappa records (no guard). Usage: D66_NUISANCE=... d81p_ev_job.sh GPU PREFIX COND CAP UNIT OFFSET
set -euo pipefail
gpu=$1; prefix=$2; cond=$3; cap=$4; unit=$5; off=$6
root=$(cd "$(dirname "$0")/.." && pwd)
pilot=/mnt/newssd/cjkim/td/d37/pilot01
dev=/mnt/newssd/cjkim/td/d36/dev11_20261207
sim="$HOME/simdist"
env=(-e "D79_CAP=$cap" -e "D81P_OFFSET=$off" -e "D84_MEMBERS=${D84_MEMBERS:?}")
case "$cond" in n) env+=(-e "D66_NUISANCE=${D66_NUISANCE:?}");; 0) env+=(-e D66_NUISANCE=);; *) exit 2;; esac
# Design 134: D134_LEG (default empty) = a K_p fault for d53_legpatch in the evaluation (e.g. ALL:0.35), on top of the cap.
env+=(-e "D53_LEG=${D134_LEG:-}")
# Design 140: D129_RESTAND (default empty) = the re-stand harness in the evaluation (d84e_eval.py).
env+=(-e "D129_RESTAND=${D129_RESTAND:-}")
for m in ${D84_MEMBERS//,/ }; do test -s "$root/checkpoints/students/${m}_$((71 + unit))/params.pkl"; done
mkdir -p "$root/checkpoints/models"  # mount point for the read-only world-model mount
out="$root/eval/$cap/$unit/${prefix}_${cond}_s$off"
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8
if [[ -s $out/finished.txt && -s $out/planner_eval.json ]]; then exit 0; fi
extra=()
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
    "${extra[@]}" -w /work simdist:latest python /experiment/d84e_eval.py "$prefix" "$unit" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/planner_eval.json"
date -Iseconds > "$out/finished.txt"
