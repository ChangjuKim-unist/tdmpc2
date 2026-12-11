#!/usr/bin/env bash
# Design 62: one task-matched teacher with the evaluation hold (D61_TASK=1 command and starts; D62_HOLD=1: zero action for 25 steps after resets; PPO 1000 iterations
# from the nominal checkpoint, export, record 32x2048, process, BC 4000), with the leg fault LEGSPEC in every environment.
# Usage: d62_teacher.sh GPU NAME LEGSPEC   e.g. d62_teacher.sh 0 FL005 dr:FL:0.00,0.10
set -euo pipefail
gpu=$1; name=$2; spec=$3
run=$(cd "$(dirname "$0")/.." && pwd)
ret="$run/teacher_$name"
mkdir -p "$ret/scripts"
exec 9>"$ret/driver.lock"
flock 9
files=(d53_stage.sh d53_expert.py d53_legpatch.py leg_fault.py d37_expert.py d61_task.py d62_hold.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/scripts/$f"; done
export D53_LEG="$spec" D53_SEED=53 D53_ITERS=1000 D61_TASK=1 D62_HOLD=1
for stage in train export record process fit; do
    bash "$ret/scripts/d53_stage.sh" "$gpu" "$stage"
    echo "$(date -Iseconds) teacher_$name finished stage $stage"
done
