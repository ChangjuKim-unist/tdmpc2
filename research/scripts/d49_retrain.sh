#!/usr/bin/env bash
# Design 49 (copy of d47_retrain.sh, students named d49_ndr): narrow DR around the identified cap (U(lo, hi), design-45 code and budget), then DAgger per seed with the same range.
# Usage: d49_retrain.sh GPU LO HI SEED...   e.g. d47_retrain.sh 0 0.38 0.42 71 72 73 74 75 76
set -euo pipefail
gpu=$1; lo=$2; hi=$3; shift 3; seeds=("$@")
run=$(cd "$(dirname "$0")/.." && pwd)
tag=$(printf "%03d_%03d" "$(python3 -c "print(round($lo*100))")" "$(python3 -c "print(round($hi*100))")")
ret="$run/ndr$tag"
mkdir -p "$ret/scripts" "$run/checkpoints/students"
exec 9>"$ret/driver.lock"
flock 9
cp -n "$run"/scripts/{d45_stage.sh,d45_expert.py,d37_expert.py} "$ret/scripts/"
for f in d45_stage.sh d45_expert.py d37_expert.py; do cmp "$run/scripts/$f" "$ret/scripts/$f"; done
export D45_RANGE="$lo,$hi"
for stage in train export record process fit; do
    bash "$ret/scripts/d45_stage.sh" "$gpu" "$stage"
    echo "$(date -Iseconds) ndr$tag finished stage $stage"
done
mkdir -p "$ret/dagger/scripts"
cp -n "$run"/scripts/{d41_collect.py,d41_train.py,d41_job.sh,d37_eval.py} "$ret/dagger/scripts/"
export D41_SRC="$ret/dr" D41_CAP="dr:$lo,$hi" D41_WM=go1_paper:368920
d="$ret/dagger/scripts/d41_job.sh"
bash "$d" "$gpu" prepare replay 1 shared
bash "$d" "$gpu" collect dagger 1 shared
for s in "${seeds[@]}"; do
    bash "$d" "$gpu" fit dagger 1 "$s"
    bash "$d" "$gpu" collect dagger 2 "$s"
    bash "$d" "$gpu" fit dagger 2 "$s"
    dst="$run/checkpoints/students/d49_ndr_$s"
    src="$ret/dagger/checkpoints/students/d41_dagger_${s}_r2"
    [[ -d $dst ]] || cp -R "$src" "$dst"
    cmp "$src/params.pkl" "$dst/params.pkl"
    echo "$(date -Iseconds) ndr$tag finished student $s"
done
date -Iseconds > "$ret/finished.txt"
