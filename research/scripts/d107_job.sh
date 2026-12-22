#!/usr/bin/env bash
# Design 107: d106_job.sh with per-leg teachers. D107_LEG_DRS = "FR=DIR,FL=DIR,RR=DIR,RL=DIR" (each a teacher's dr folder). prepare
# runs d107_replay.py (cap dataset of D41_SRC plus the four leg datasets); collect runs d107_collect.py (cap rows by D41_SRC's
# teacher, each leg row by its leg's exported policy at iteration 4998 + D53_ITERS).
# Design 106: d105_job.sh with per-hypothesis teachers. prepare runs d106_replay.py (cap teacher dataset of D41_SRC = design 95's dr
# folder, plus the leg teacher dataset of D106_LEG_DR, both featurised with design 95's BC student); collect runs d106_collect.py
# (cap rows labelled by D41_SRC's teacher, leg rows by D106_LEG_DR's exported policy at iteration 4998 + D53_ITERS).
# Design 105: d93_job.sh whose collect step runs d105_collect.py (hypothesis mixture, identification speeds) with its environment.
# Design 93: copy of d67_job.sh with more DAgger rounds and pooled drivers. Round r >= 2 is driven by the round r-1 students of
# D93_SEEDS together (D93_ENV_SEEDS starts per speed), so one collection labels all of them; every student fits on all labels.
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
dsmount="$src/datasets"
case "$kind" in
    prepare)
        out="$root/replay"; result=replay.json
        capds=$(cat "$src/dataset.txt"); legds=()
        mkdir -p "$root/ds/sim/$capds" "$root/ds/models"
        dsmount="$root/ds"
        extra+=(-v "$src/datasets/sim/$capds:/workspace/simdist/datasets/sim/$capds:ro")
        # leg datasets are mounted as LEG_NAME: teachers recorded in the same second share a dataset name
        for pair in ${D107_LEG_DRS//,/ }; do leg=${pair%%=*}; ldr=${pair#*=}; ds=$(cat "$ldr/dataset.txt"); legds+=("${leg}_$ds")
            mkdir -p "$root/ds/sim/${leg}_$ds"; extra+=(-v "$ldr/datasets/sim/$ds:/workspace/simdist/datasets/sim/${leg}_$ds:ro"); done
        [[ ${#legds[@]} == 4 ]]
        job=(/experiment/d107_replay.py "$capds" "${legds[@]}");;
    collect)
        out="$root/collect/$arm/r$r/$seed"; result=collection.json
        student=d39_student
        pool=""
        if [[ $r -ge 2 ]]; then
            for s in ${D93_SEEDS:?}; do pool="$pool,d41_dagger_${s}_r$((r - 1))"; done
            pool=${pool#,}; student=${pool%%,*}
        fi
        legit=${D107_LEG_ITER:-$((4998 + ${D53_ITERS:?}))}  # D107_LEG_ITER only for the smoke test
        pols=""
        : "${D107_LEG_DRS:?}"
        for pair in ${D107_LEG_DRS//,/ }; do leg=${pair%%=*}; ldr=${pair#*=}; lrun=$(cat "$ldr/rl_run.txt")
            test -s "$ldr/rl/$lrun/policies/policy_$legit.pt"
            extra+=(-v "$ldr/rl/$lrun/policies:/legpol_$leg:ro"); pols="$pols,$leg=/legpol_$leg/policy_$legit.pt"; done
        extra+=(-e "D107_LEG_POLICIES=${pols#,}")
        job=(/experiment/d107_collect.py "$arm" "$r" "$student" --cap "$cap" --world-model "${D41_WM:-d37_final:369920}");;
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
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e SIMDIST_RL_DIR=/work/rl -e "D67_NDR=${D67_NDR:?}" -e "D53_ITERS=${D53_ITERS:-240}" \
    -e "D93_ENV_SEEDS=${D93_ENV_SEEDS:?}" -e "D93_POOL=${pool:-}" -e D93_POOLED=1 -e "D58_STEPS=${D58_STEPS:?}" -e "D105_PLEG=${D105_PLEG:?}" -e "D105_KLEG=${D105_KLEG:?}" -e "D105_SEED=${D105_SEED:?}" -e "D105_SPEEDS=${D105_SPEEDS:?}" \
    -v "$sim:/workspace/simdist:ro" -v "$root/scripts:/experiment:ro" -v "$root:/study:ro" -v "$out:/work" \
    -v "$src/rl:/work/rl:ro" -v "$src/rl_run.txt:/work/rl_run.txt:ro" \
    -v "$dsmount:/workspace/simdist/datasets:ro" -v "$ckpt:/workspace/simdist/checkpoints:ro" \
    -v "$src/models:/workspace/simdist/checkpoints/models:ro" \
    -v "$sim/checkpoints/models/go1_paper:/workspace/simdist/checkpoints/models/go1_paper:ro" \
    "${extra[@]}" -w /work simdist:latest python "${job[@]}" > "$out/run.$(date +%s).log" 2>&1
test -s "$out/$result"
date -Iseconds > "$out/finished.txt"
