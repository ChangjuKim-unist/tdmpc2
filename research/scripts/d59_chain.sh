#!/usr/bin/env bash
# Design 59: the design-58 distillation (DAgger 6 rounds, 4096 labels per env, fit 3000) for one design-56 teacher (PPO 1000
# iterations). Generalises d58_chain.sh: teacher folder name, labelling fault (D53_LEG) and student prefix are arguments.
# Usage: d59_chain.sh GPU NAME LEGSPEC PREFIX shared   (replay + shared round-1 labels from the teacher's BC student)
#        d59_chain.sh GPU NAME LEGSPEC PREFIX SEED     (rounds 1-6 for one seed; round 6 is copied to PREFIX_SEED)
set -euo pipefail
gpu=$1; name=$2; spec=$3; prefix=$4; s=$5
run=$(cd "$(dirname "$0")/.." && pwd)
ret="$run/teacher_$name"
d="$ret/dagger/scripts/d53_dagger_job.sh"
export D41_SRC="/mnt/newssd/cjkim/td/d56/run/teacher_$name/dr" D41_CAP=1.0 D41_WM=go1_paper:368920
export D53_LEG="$spec" D53_SEED=53 D53_ITERS=1000 D58_QUOTA=4096 D58_STEPS=3000
if [[ $s == shared ]]; then
    bash "$d" "$gpu" prepare replay 1 shared
    bash "$d" "$gpu" collect dagger 1 shared
    echo "$(date -Iseconds) teacher_$name finished shared round 1"
    exit 0
fi
for r in 1 2 3 4 5 6; do
    if ((r > 1)); then bash "$d" "$gpu" collect dagger "$r" "$s"; fi
    bash "$d" "$gpu" fit dagger "$r" "$s"
    echo "$(date -Iseconds) teacher_$name seed $s finished round $r"
done
src="$ret/dagger/checkpoints/students/d41_dagger_${s}_r6"
dst="$run/checkpoints/students/${prefix}_$s"
[[ -d $dst ]] || cp -R "$src" "$dst"
cmp "$src/params.pkl" "$dst/params.pkl"
echo "$(date -Iseconds) teacher_$name finished student ${prefix}_$s"
