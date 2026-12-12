#!/usr/bin/env bash
# Design 67 (copy of d49_retrain.sh): cap DR U(lo, hi) expert -> BC -> DAgger (two rounds per seed, same code and budget as
# design 49) with nuisance DR (D67_NDR) in PPO, the BC recording and the DAgger labelling simulator. Students PREFIX_SEED.
# Usage: D67_NDR=... d67_retrain.sh GPU LO HI PREFIX SEED...   e.g. d67_retrain.sh 0 0.28 0.32 d67_ndr 71 72 73 75 76
set -euo pipefail
gpu=$1; lo=$2; hi=$3; prefix=$4; shift 4; seeds=("$@")
: "${D67_NDR:?}"
run=$(cd "$(dirname "$0")/.." && pwd)
tag=$(printf "%03d_%03d" "$(python3 -c "print(round($lo*100))")" "$(python3 -c "print(round($hi*100))")")
ret="$run/${prefix}_$tag"
mkdir -p "$ret/scripts" "$run/checkpoints/students"
exec 9>"$ret/driver.lock"
flock 9
files=(d67_stage.sh d67_expert.py d67_ndr.py d45_expert.py d37_expert.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/scripts/$f"; done
echo "$D67_NDR" > "$ret/ndr.txt"
export D45_RANGE="$lo,$hi"
for stage in train export record process fit; do
    bash "$ret/scripts/d67_stage.sh" "$gpu" "$stage"
    echo "$(date -Iseconds) ${prefix}_$tag finished stage $stage"
done
mkdir -p "$ret/dagger/scripts"
files=(d41_collect.py d41_train.py d67_job.sh d67_collect.py d67_ndr.py d37_eval.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/dagger/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/dagger/scripts/$f"; done
export D41_SRC="$ret/dr" D41_CAP="dr:$lo,$hi" D41_WM=go1_paper:368920
d="$ret/dagger/scripts/d67_job.sh"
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
    echo "$(date -Iseconds) ${prefix}_$tag finished student $s"
done
date -Iseconds > "$ret/finished.txt"
