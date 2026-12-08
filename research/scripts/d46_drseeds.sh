#!/usr/bin/env bash
# Design 46: DR students for DAgger seeds 74-76 from the design-45 DR teacher and shared round-1 data (same procedure as 71-73).
# Usage: d46_drseeds.sh GPU
set -euo pipefail
gpu=$1
run=$(cd "$(dirname "$0")/.." && pwd)
drs=/mnt/newssd/cjkim/td/d45/drs
export D41_SRC="$drs/dr" D41_CAP=dr D41_WM=go1_paper:368920
d="$drs/dagger/scripts/d41_job.sh"
for s in 74 75 76; do
    bash "$d" "$gpu" fit dagger 1 "$s"
    bash "$d" "$gpu" collect dagger 2 "$s"
    bash "$d" "$gpu" fit dagger 2 "$s"
    src="$drs/dagger/checkpoints/students/d41_dagger_${s}_r2"; dst="$run/checkpoints/students/d43_dr_$s"
    [[ -d $dst ]] || cp -R "$src" "$dst"
    cmp "$src/params.pkl" "$dst/params.pkl"
    echo "$(date -Iseconds) DR student $s ready"
done
