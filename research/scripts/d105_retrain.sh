#!/usr/bin/env bash
# Design 105: d93_retrain.sh (PPO teacher, record, BC, then D93_ROUNDS DAgger rounds of pooled labels) for the identification
# walker: the teacher pipeline is d105_stage.sh (d105_expert.py: cap U(LO, HI) per reset mixed with one-leg K_p faults by d105_mix,
# nuisance DR, the D62_HOLD option) and the DAgger labelling is d105_job.sh (d105_collect.py: the same mixture, speeds D105_SPEEDS).
# The mixture seed is D105_SEED_BASE + PPO seed. No TEACHER_FROM reuse.
# Usage: D67_NDR=... D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D105_PLEG=... D105_KLEG=... D105_SPEEDS=... D105_SEED_BASE=...
#        d105_retrain.sh GPU PPO_SEED LO HI PREFIX SEED...
set -euo pipefail
gpu=$1; export D81_PPO_SEED=$2; lo=$3; hi=$4; prefix=$5; shift 5; seeds=("$@")
: "${D67_NDR:?}" "${D93_ROUNDS:?}" "${D93_ENV_SEEDS:?}" "${D58_STEPS:?}" "${D105_PLEG:?}" "${D105_KLEG:?}" "${D105_SPEEDS:?}" "${D105_SEED_BASE:?}"
export D105_SEED=$((D105_SEED_BASE + D81_PPO_SEED))
run=$(cd "$(dirname "$0")/.." && pwd)
tag=$(printf "%03d_%03d" "$(python3 -c "print(round($lo*100))")" "$(python3 -c "print(round($hi*100))")")
ret="$run/${prefix}_$tag"
mkdir -p "$ret/scripts" "$run/checkpoints/students"
exec 9>"$ret/driver.lock"
flock 9
echo "$D67_NDR" > "$ret/ndr.txt"
echo "rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters ${D53_ITERS:-240} ppo_seed $D81_PPO_SEED" \
    "pleg $D105_PLEG kleg $D105_KLEG speeds $D105_SPEEDS mix_seed $D105_SEED hold ${D62_HOLD:-0}" > "$ret/distill.txt"
export D45_RANGE="$lo,$hi"
files=(d105_stage.sh d105_expert.py d105_mix.py leg_fault.py d62_hold.py d67_expert.py d67_ndr.py d45_expert.py d37_expert.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/scripts/$f"; done
for stage in train export record process fit; do
    bash "$ret/scripts/d105_stage.sh" "$gpu" "$stage"
    echo "$(date -Iseconds) ${prefix}_$tag finished stage $stage"
done
src="$ret/dr"
mkdir -p "$ret/dagger/scripts"
files=(d41_collect.py d41_train.py d105_job.sh d105_collect.py d105_mix.py leg_fault.py d67_ndr.py d37_eval.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/dagger/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/dagger/scripts/$f"; done
export D41_SRC="$src" D41_CAP="dr:$lo,$hi" D41_WM=go1_paper:368920 D93_SEEDS="${seeds[*]}"
d="$ret/dagger/scripts/d105_job.sh"
bash "$d" "$gpu" prepare replay 1 shared
for ((r = 1; r <= D93_ROUNDS; r++)); do
    bash "$d" "$gpu" collect dagger "$r" shared
    for s in "${seeds[@]}"; do bash "$d" "$gpu" fit dagger "$r" "$s"; done
    echo "$(date -Iseconds) ${prefix}_$tag finished round $r"
done
for s in "${seeds[@]}"; do
    s0="$ret/dagger/checkpoints/students/d41_dagger_${s}_r$D93_ROUNDS"; dst="$run/checkpoints/students/${prefix}_$s"
    [[ -d $dst ]] || cp -R "$s0" "$dst"
    cmp "$s0/params.pkl" "$dst/params.pkl"
done
date -Iseconds > "$ret/finished.txt"
