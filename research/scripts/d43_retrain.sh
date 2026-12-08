#!/usr/bin/env bash
# Design 43: the design-41 DAgger pipeline at the nominal (1.0) or true (0.4) torque cap.
# Usage (inside a run root whose scripts/ holds this file): d43_retrain.sh nominal|oracle gpuA gpuB
set -euo pipefail
arm=$1; gpus=("$2" "$3")
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
case "$arm" in nominal) cap=1.0;; oracle) cap=0.4;; *) exit 2;; esac
export D41_SRC=/mnt/newssd/cjkim/td/d37/pilot01/$arm D41_CAP=$cap
exec 9>driver.lock
flock -n 9
ckpt="$root/checkpoints/students"
bc=/mnt/newssd/cjkim/td/d40/go1starts01/by_arm/$arm/checkpoints/students/d39_student
mkdir -p "$ckpt" "$root/checkpoints/models"
[[ -d $ckpt/d39_student ]] || cp -R "$bc" "$ckpt/"
(cd "$ckpt/d39_student" && sha256sum config.json params.pkl scaler_params.json) > initial.sha256
(cd "$bc" && sha256sum config.json params.pkl scaler_params.json) | diff - initial.sha256
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
wave() {
    local i=0 ret=0; local -a pids=() args=()
    for job in "$@"; do
        read -ra args <<< "$job"
        bash scripts/d41_job.sh "${gpus[$i]}" "${args[@]}" & pids+=("$!"); i=$((i+1))
    done
    for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
    if ((ret)); then echo "$(date -Iseconds) FAILED: $*"; return 1; fi
    echo "$(date -Iseconds) finished: $*"
}
echo "$(date -Iseconds) starting $arm cap $cap"
wave "prepare replay 1 shared" "collect dagger 1 shared"
wave "fit dagger 1 71" "fit dagger 1 72"
wave "fit dagger 1 73" "collect dagger 2 71"
wave "collect dagger 2 72" "collect dagger 2 73"
wave "fit dagger 2 71" "fit dagger 2 72"
wave "fit dagger 2 73"
date -Iseconds > finished.txt
