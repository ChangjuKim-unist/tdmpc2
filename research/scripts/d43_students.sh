#!/usr/bin/env bash
# Collect the three retrained students per calibration under design-43 names and record their hashes.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
td=/mnt/newssd/cjkim/td
mkdir -p "$root/checkpoints/students" "$root/checkpoints/models" "$root/train"
for s in 71 72 73; do
    for pair in "est:$td/d41/dagger01" "nom:$td/d43/retrain/nominal" "orc:$td/d43/retrain/oracle"; do
        src="${pair#*:}/checkpoints/students/d41_dagger_${s}_r2"; dst="$root/checkpoints/students/d43_${pair%%:*}_$s"
        test -s "$src/params.pkl"
        [[ -d $dst ]] || cp -R "$src" "$dst"
        cmp "$src/params.pkl" "$dst/params.pkl"
    done
done
(cd "$root/checkpoints/students" && sha256sum */params.pkl) > "$root/students.sha256"
