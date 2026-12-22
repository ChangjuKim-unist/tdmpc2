#!/usr/bin/env bash
# Design 107: d106_retrain.sh with per-leg teachers. For PPO seed S: design 95's BC student and cap teacher S (CAP_ROOT/d95_k028_pS),
# replay = design 95's cap recording + every fourth window of each leg teacher's recording (d107_replay.py), D93_ROUNDS pooled DAgger
# rounds (d107_job.sh, d107_collect.py) on the d105_mix mixture (cap U(0.28, 0.38) with nominal gains, or with probability D105_PLEG
# one leg, uniform over the four, at K_p U(D105_KLEG) with the nominal cap) at the speeds D105_SPEEDS: cap rows labelled by design
# 95's teacher S, each leg row by the teacher of its leg, ROOT/${LEG_PREFIX}LEG_pS_028_038. Mixture seed D105_SEED_BASE + S.
# Usage: D67_NDR=... D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D53_ITERS=1000 D105_PLEG=... D105_KLEG=... D105_SPEEDS=...
#        D105_SEED_BASE=... CAP_ROOT=... LEG_PREFIX=... d107_retrain.sh GPU PPO_SEED PREFIX SEED...
set -euo pipefail
gpu=$1; export D81_PPO_SEED=$2; prefix=$3; shift 3; seeds=("$@")
: "${D67_NDR:?}" "${D93_ROUNDS:?}" "${D93_ENV_SEEDS:?}" "${D58_STEPS:?}" "${D53_ITERS:?}" "${D105_PLEG:?}" "${D105_KLEG:?}" "${D105_SPEEDS:?}"
: "${D105_SEED_BASE:?}" "${CAP_ROOT:?}" "${LEG_PREFIX:?}"
export D105_SEED=$((D105_SEED_BASE + D81_PPO_SEED))
run=$(cd "$(dirname "$0")/.." && pwd)
ret="$run/${prefix}_028_038"
capf="$CAP_ROOT/d95_k028_p${D81_PPO_SEED}_028_038"
mkdir -p "$ret/dagger/scripts" "$ret/dagger/checkpoints/students" "$ret/dagger/checkpoints/models" "$run/checkpoints/students"
exec 9>"$ret/driver.lock"
flock 9
grep -q "rounds 6 env_seeds 12 steps 3000 iters 1000 ppo_seed $D81_PPO_SEED " "$capf/distill.txt"
grep -q "D81 PPO seed $D81_PPO_SEED" "$capf"/dr/train.*.log
drs=""
for leg in FR FL RR RL; do
    legf="$run/${LEG_PREFIX}${leg}_p${D81_PPO_SEED}_028_038"
    test -s "$legf/finished.txt"
    grep -q "D81 PPO seed $D81_PPO_SEED" "$legf"/dr/train.*.log
    grep -q "D105 legs \['$leg'\]" "$legf"/dr/train.*.log
    grep -q "D105 mixture attached: P_LEG 1.0, leg K_p scale U(0.0, 0.0)" "$legf"/dr/train.*.log
    drs="$drs,$leg=$legf/dr"
done
[[ -d "$ret/dagger/checkpoints/students/d39_student" ]] || cp -r "$capf/dagger/checkpoints/students/d39_student" "$ret/dagger/checkpoints/students/"
cmp "$capf/dagger/checkpoints/students/d39_student/params.pkl" "$ret/dagger/checkpoints/students/d39_student/params.pkl"
echo "$D67_NDR" > "$ret/ndr.txt"
echo "rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS ppo_seed $D81_PPO_SEED pleg $D105_PLEG" \
    "kleg $D105_KLEG speeds $D105_SPEEDS mix_seed $D105_SEED cap_teacher $capf leg_teachers ${drs#,}" > "$ret/distill.txt"
files=(d41_collect.py d41_train.py d107_job.sh d107_collect.py d107_replay.py d106_replay.py d105_mix.py leg_fault.py d67_ndr.py d37_eval.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/dagger/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/dagger/scripts/$f"; done
export D41_SRC="$capf/dr" D41_CAP="dr:0.28,0.38" D41_WM=go1_paper:368920 D93_SEEDS="${seeds[*]}" D107_LEG_DRS="${drs#,}"
d="$ret/dagger/scripts/d107_job.sh"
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
