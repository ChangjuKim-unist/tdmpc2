#!/usr/bin/env bash
# Design 53: one leg-fault teacher (PPO 240 iterations from the nominal checkpoint, export, record 32x2048, process, BC 4000)
# and DAgger students (2 rounds, labels in the same leg-fault simulator), design-45 code and budget.
# Usage: d53_teacher.sh GPU NAME LEGSPEC PREFIX SEED...   e.g. d53_teacher.sh 0 orc FL:0 d53_orc 71 72 73 74 75 76
set -euo pipefail
gpu=$1; name=$2; spec=$3; prefix=$4; shift 4; seeds=("$@")
run=$(cd "$(dirname "$0")/.." && pwd)
ret="$run/teacher_$name"
mkdir -p "$ret/scripts" "$run/checkpoints/students"
exec 9>"$ret/driver.lock"
flock 9
files=(d53_stage.sh d53_expert.py d53_legpatch.py leg_fault.py d37_expert.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/scripts/$f"; done
export D53_LEG="$spec" D53_SEED=53
for stage in train export record process fit; do
    bash "$ret/scripts/d53_stage.sh" "$gpu" "$stage"
    echo "$(date -Iseconds) teacher_$name finished stage $stage"
done
mkdir -p "$ret/dagger/scripts"
dfiles=(d41_collect.py d41_train.py d53_dagger_job.sh d53_collect.py d53_legpatch.py leg_fault.py d37_eval.py)
cp -n "${dfiles[@]/#/$run/scripts/}" "$ret/dagger/scripts/"
for f in "${dfiles[@]}"; do cmp "$run/scripts/$f" "$ret/dagger/scripts/$f"; done
export D41_SRC="$ret/dr" D41_CAP=1.0 D41_WM=go1_paper:368920
d="$ret/dagger/scripts/d53_dagger_job.sh"
bash "$d" "$gpu" prepare replay 1 shared
bash "$d" "$gpu" collect dagger 1 shared
for s in "${seeds[@]}"; do
    bash "$d" "$gpu" fit dagger 1 "$s"
    bash "$d" "$gpu" collect dagger 2 "$s"
    bash "$d" "$gpu" fit dagger 2 "$s"
    dst="$run/checkpoints/students/${prefix}_$s"
    src="$ret/dagger/checkpoints/students/d41_dagger_${s}_r2"
    [[ -d $dst ]] || cp -R "$src" "$dst"
    cmp "$src/params.pkl" "$dst/params.pkl"
    echo "$(date -Iseconds) teacher_$name finished student $s"
done
date -Iseconds > "$ret/finished.txt"
