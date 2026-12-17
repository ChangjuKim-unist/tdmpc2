#!/usr/bin/env bash
# Design 93: d67_retrain.sh (same teacher, BC and nuisance DR) with a longer distillation: D93_ROUNDS DAgger rounds of pooled labels
# (d93_job.sh; 2 x D93_ENV_SEEDS envs x 1024 labels per round, D58_STEPS fit steps per round). With TEACHER_FROM (a finished
# d67_retrain folder of the same range and PPO seed) its teacher, recording and BC student are reused instead of trained.
# Usage: D67_NDR=... D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 [TEACHER_FROM=DIR] d93_retrain.sh GPU PPO_SEED LO HI PREFIX SEED...
set -euo pipefail
gpu=$1; export D81_PPO_SEED=$2; lo=$3; hi=$4; prefix=$5; shift 5; seeds=("$@")
: "${D67_NDR:?}" "${D93_ROUNDS:?}" "${D93_ENV_SEEDS:?}" "${D58_STEPS:?}"
run=$(cd "$(dirname "$0")/.." && pwd)
tag=$(printf "%03d_%03d" "$(python3 -c "print(round($lo*100))")" "$(python3 -c "print(round($hi*100))")")
ret="$run/${prefix}_$tag"
mkdir -p "$ret/scripts" "$run/checkpoints/students"
exec 9>"$ret/driver.lock"
flock 9
echo "$D67_NDR" > "$ret/ndr.txt"
echo "rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters ${D53_ITERS:-240} ppo_seed $D81_PPO_SEED teacher_from ${TEACHER_FROM:-none}" > "$ret/distill.txt"
export D45_RANGE="$lo,$hi"
if [[ -n ${TEACHER_FROM:-} ]]; then
    [[ $(basename "$TEACHER_FROM") == *_$tag ]] || { echo "range of $TEACHER_FROM is not $tag" >&2; exit 1; }
    grep -q "D81 PPO seed $D81_PPO_SEED" "$TEACHER_FROM"/dr/train.*.log || { echo "PPO seed mismatch in $TEACHER_FROM" >&2; exit 1; }
    src="$TEACHER_FROM/dr"
    mkdir -p "$ret/dagger/checkpoints/students" "$ret/dagger/checkpoints/models"
    [[ -d "$ret/dagger/checkpoints/students/d39_student" ]] || cp -r "$TEACHER_FROM/dagger/checkpoints/students/d39_student" "$ret/dagger/checkpoints/students/"
else
    files=(d67_stage.sh d67_expert.py d67_ndr.py d45_expert.py d37_expert.py)
    cp -n "${files[@]/#/$run/scripts/}" "$ret/scripts/"
    for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/scripts/$f"; done
    for stage in train export record process fit; do
        bash "$ret/scripts/d67_stage.sh" "$gpu" "$stage"
        echo "$(date -Iseconds) ${prefix}_$tag finished stage $stage"
    done
    src="$ret/dr"
fi
mkdir -p "$ret/dagger/scripts"
files=(d41_collect.py d41_train.py d93_job.sh d67_collect.py d67_ndr.py d37_eval.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/dagger/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/dagger/scripts/$f"; done
export D41_SRC="$src" D41_CAP="dr:$lo,$hi" D41_WM=go1_paper:368920 D93_SEEDS="${seeds[*]}"
d="$ret/dagger/scripts/d93_job.sh"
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
