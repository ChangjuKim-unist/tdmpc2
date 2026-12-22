#!/usr/bin/env bash
# Design 106: per-hypothesis teacher distillation of the identification walker. For PPO seed S the student starts from design 95's
# BC student (CAP_FROM_S/dagger/checkpoints/students/d39_student, the start of R's recipe), its replay is design 95's cap teacher
# recording plus this design's leg teacher recording (d106_replay.py), and D93_ROUNDS pooled DAgger rounds (d106_job.sh,
# d106_collect.py) label the d105_mix mixture (cap U(0.28, 0.38) with nominal gains, or with probability D105_PLEG one leg at K_p
# U(D105_KLEG) with the nominal cap) at the speeds D105_SPEEDS: cap rows by design 95's teacher S, leg rows by leg teacher S.
# Mixture seed D105_SEED_BASE + S. CAP_FROM_S = $CAP_ROOT/d95_k028_pS_028_038, LEG_FROM_S = $run/${LEG_PREFIX}S_028_038.
# Usage: D67_NDR=... D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D53_ITERS=1000 D105_PLEG=... D105_KLEG=... D105_SPEEDS=...
#        D105_SEED_BASE=... CAP_ROOT=... LEG_PREFIX=... d106_retrain.sh GPU PPO_SEED PREFIX SEED...
set -euo pipefail
gpu=$1; export D81_PPO_SEED=$2; prefix=$3; shift 3; seeds=("$@")
: "${D67_NDR:?}" "${D93_ROUNDS:?}" "${D93_ENV_SEEDS:?}" "${D58_STEPS:?}" "${D53_ITERS:?}" "${D105_PLEG:?}" "${D105_KLEG:?}" "${D105_SPEEDS:?}"
: "${D105_SEED_BASE:?}" "${CAP_ROOT:?}" "${LEG_PREFIX:?}"
export D105_SEED=$((D105_SEED_BASE + D81_PPO_SEED))
run=$(cd "$(dirname "$0")/.." && pwd)
ret="$run/${prefix}_028_038"
capf="$CAP_ROOT/d95_k028_p${D81_PPO_SEED}_028_038"; legf="$run/${LEG_PREFIX}${D81_PPO_SEED}_028_038"
mkdir -p "$ret/dagger/scripts" "$ret/dagger/checkpoints/students" "$ret/dagger/checkpoints/models" "$run/checkpoints/students"
exec 9>"$ret/driver.lock"
flock 9
# the cap teacher, its recording and BC student are design 95's for this PPO seed; the leg teacher is finished and has this PPO seed
grep -q "rounds 6 env_seeds 12 steps 3000 iters 1000 ppo_seed $D81_PPO_SEED " "$capf/distill.txt"
grep -q "D81 PPO seed $D81_PPO_SEED" "$capf"/dr/train.*.log
test -s "$legf/finished.txt"
grep -q "D81 PPO seed $D81_PPO_SEED" "$legf"/dr/train.*.log
grep -q "D105 mixture attached: P_LEG 1.0" "$legf"/dr/train.*.log
[[ -d "$ret/dagger/checkpoints/students/d39_student" ]] || cp -r "$capf/dagger/checkpoints/students/d39_student" "$ret/dagger/checkpoints/students/"
cmp "$capf/dagger/checkpoints/students/d39_student/params.pkl" "$ret/dagger/checkpoints/students/d39_student/params.pkl"
echo "$D67_NDR" > "$ret/ndr.txt"
echo "rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS ppo_seed $D81_PPO_SEED pleg $D105_PLEG" \
    "kleg $D105_KLEG speeds $D105_SPEEDS mix_seed $D105_SEED cap_teacher $capf leg_teacher $legf" > "$ret/distill.txt"
files=(d41_collect.py d41_train.py d106_job.sh d106_collect.py d106_replay.py d105_mix.py leg_fault.py d67_ndr.py d37_eval.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/dagger/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/dagger/scripts/$f"; done
export D41_SRC="$capf/dr" D41_CAP="dr:0.28,0.38" D41_WM=go1_paper:368920 D93_SEEDS="${seeds[*]}" D106_LEG_DR="$legf/dr"
d="$ret/dagger/scripts/d106_job.sh"
bash "$d" "$gpu" prepare replay 1 shared
for ((r = 1; r <= D93_ROUNDS; r++)); do
    bash "$d" "$gpu" collect dagger "$r" shared
    for s in "${seeds[@]}"; do bash "$d" "$gpu" fit dagger "$r" "$s"; done
    echo "$(date -Iseconds) ${prefix} finished round $r"
done
for s in "${seeds[@]}"; do
    s0="$ret/dagger/checkpoints/students/d41_dagger_${s}_r$D93_ROUNDS"; dst="$run/checkpoints/students/${prefix}_$s"
    [[ -d $dst ]] || cp -R "$s0" "$dst"
    cmp "$s0/params.pkl" "$dst/params.pkl"
done
date -Iseconds > "$ret/finished.txt"
