#!/usr/bin/env bash
# Design 46: retrain at one identified cap with the design-45 code and budget (range (v, v)), then DAgger per seed.
# Usage: d46_retrain.sh GPU VALUE SEED...   e.g. d46_retrain.sh 2 0.40 71 73
set -euo pipefail
gpu=$1; value=$2; shift 2; seeds=("$@")
run=$(cd "$(dirname "$0")/.." && pwd)
tag=$(printf '%03d' "$(python3 -c "print(round($value*100))")")
ret="$run/ret$tag"
mkdir -p "$ret/scripts" "$run/checkpoints/students"
exec 9>"$ret/driver.lock"
flock 9
cp -n "$run"/scripts/{d45_stage.sh,d45_expert.py,d37_expert.py} "$ret/scripts/"
for f in d45_stage.sh d45_expert.py d37_expert.py; do cmp "$run/scripts/$f" "$ret/scripts/$f"; done
export D45_RANGE="$value,$value"
for stage in train export record process fit; do
    bash "$ret/scripts/d45_stage.sh" "$gpu" "$stage"
    echo "$(date -Iseconds) ret$tag finished stage $stage"
done
mkdir -p "$ret/dagger/scripts"
cp -n "$run"/scripts/{d41_collect.py,d41_train.py,d41_job.sh,d37_eval.py} "$ret/dagger/scripts/"
export D41_SRC="$ret/dr" D41_CAP="$value" D41_WM=go1_paper:368920
d="$ret/dagger/scripts/d41_job.sh"
bash "$d" "$gpu" prepare replay 1 shared
bash "$d" "$gpu" collect dagger 1 shared
for s in "${seeds[@]}"; do
    bash "$d" "$gpu" fit dagger 1 "$s"
    bash "$d" "$gpu" collect dagger 2 "$s"
    bash "$d" "$gpu" fit dagger 2 "$s"
    dst="$run/checkpoints/students/d46_est_$s"
    src="$ret/dagger/checkpoints/students/d41_dagger_${s}_r2"
    [[ -d $dst ]] || cp -R "$src" "$dst"
    cmp "$src/params.pkl" "$dst/params.pkl"
    echo "$(date -Iseconds) ret$tag finished student $s"
done
date -Iseconds > "$ret/finished.txt"
