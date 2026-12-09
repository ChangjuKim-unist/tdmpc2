#!/usr/bin/env bash
# Design 48 driver on gpu1. Waits for design 47 to finish (one Isaac job per GPU), distills one world model per
# expert (IRG: design-47 narrow-DR expert; DR: design-45 expert), then 24 paired MPPI evaluations.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
until [[ -s /mnt/newssd/cjkim/td/d47/run/finished.txt ]]; do sleep 60; done
echo "$(date -Iseconds) design 47 finished; starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students
slot() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d46_slot.sh "$n"; }
for pair in irg:/mnt/newssd/cjkim/td/d47/run/ndr038_042/dr dr:/mnt/newssd/cjkim/td/d45/drs/dr; do
    name=${pair%%:*}; src=${pair#*:}; data=$(cat "$src/dataset.txt")
    mkdir -p "wm_$name/datasets/sim"
    [[ -d wm_$name/datasets/sim/$data ]] || cp -R "$src/datasets/sim/$data" "wm_$name/datasets/sim/"
    echo "$data" > "wm_$name/dataset.txt"
    echo "$src" > "wm_$name/expert_source.txt"
    cmp "$src/datasets/sim/$data/raw_data.hdf5" "wm_$name/datasets/sim/$data/raw_data.hdf5"
done
slot 2 "scripts/d48_distill.sh irg" "scripts/d48_distill.sh dr"
echo "$(date -Iseconds) finished distillation"
jobs=()
for log in 18 19 20 21 22 23; do
    for arm in irg_wm dr_wm irg_wm_repaired dr_wm_repaired; do jobs+=("scripts/d48_job.sh eval $arm $log"); done
done
slot 4 "${jobs[@]}"
date -Iseconds > finished.txt
