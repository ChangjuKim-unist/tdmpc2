#!/usr/bin/env bash
# Design 140: one evaluation job of any arm (d54_slot_t.sh adapter). KIND s = a student ensemble (SPEC = comma-separated member prefixes,
# d84e_ev_job.sh), t = an RL teacher acting alone (SPEC = the teacher's dr folder with rl/ and rl_run.txt, iteration D140_TITER, default
# 7496; d140_teacher_eval.py). LEG = the K_p fault (e.g. FR:0, ALL:0.35; "-" = none). The nuisance of condition n is D140_NUI (empty for
# condition 0); every job runs with the re-stand harness (D129_RESTAND=1). Output eval/CAP/UNIT/NAME_COND_sOFF.
# Usage: d140_ev_job.sh GPU KIND NAME SPEC COND CAP LEG UNIT OFF
set -euo pipefail
gpu=$1; kind=$2; name=$3; spec=$4; cond=$5; cap=$6; leg=$7; unit=$8; off=$9
root=$(cd "$(dirname "$0")/.." && pwd)
export D129_RESTAND=1 D134_LEG= D66_NUISANCE="${D140_NUI:-}"
[[ $leg == - ]] || export D134_LEG=$leg
case "$cond" in n) [[ -n $D66_NUISANCE ]] || { echo "condition n needs D140_NUI" >&2; exit 2; };; 0) export D66_NUISANCE=;; *) exit 2;; esac
if [[ $kind == s ]]; then
    export D84_MEMBERS=$spec
    exec bash "$(dirname "$0")/d84e_ev_job.sh" "$gpu" "$name" "$cond" "$cap" "$unit" "$off"
fi
[[ $kind == t ]] || exit 2
iter=${D140_TITER:-7496}
test -s "$spec/rl/$(cat "$spec/rl_run.txt")/policies/policy_$iter.pt"
pilot=/mnt/newssd/cjkim/td/d37/pilot01
dev=/mnt/newssd/cjkim/td/d36/dev11_20261207
sim="$HOME/simdist"
env=(-e "D79_CAP=$cap" -e "D81P_OFFSET=$off" -e SIMDIST_RL_DIR=/rl -e "D57_RUN=$(cat "$spec/rl_run.txt")" -e "D57_ITER=$iter"
     -e "D66_NUISANCE=$D66_NUISANCE" -e "D53_LEG=$D134_LEG" -e D129_RESTAND=1)
mkdir -p "$root/checkpoints/models"
out="$root/eval/$cap/$unit/${name}_${cond}_s$off"
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8
if [[ -s $out/finished.txt && -s $out/planner_eval.json ]]; then exit 0; fi
extra=(-v "$spec/rl:/rl:ro")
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
    "${extra[@]}" -w /work simdist:latest python /experiment/d140_teacher_eval.py "$name" "$unit" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/planner_eval.json"
date -Iseconds > "$out/finished.txt"
