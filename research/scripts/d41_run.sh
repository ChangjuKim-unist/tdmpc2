#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
ckpt="$root/checkpoints/students"
mkdir -p "$ckpt" checkpoints/models
if [[ ! -d $ckpt/d39_student ]]; then
    cp -R /mnt/newssd/cjkim/td/d39/go1prior01/checkpoints/students/d39_student "$ckpt/"
fi
(cd "$ckpt/d39_student" && sha256sum config.json params.pkl scaler_params.json) > initial.sha256
diff /mnt/newssd/cjkim/td/d39/go1prior01/b1/cap03/estimated/fit/student.sha256 initial.sha256
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
wave() {
    local commands=("$@") gpu=0
    local -a pids=() args=()
    for job in "${commands[@]}"; do
        read -ra args <<< "$job"
        bash scripts/d41_job.sh "$gpu" "${args[@]}" &
        pids+=("$!")
        gpu=$((gpu+1))
    done
    local ret=0
    for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
    if ((ret)); then echo "$(date -Iseconds) FAILED: $*"; return 1; fi
    echo "$(date -Iseconds) finished: $*"
}
echo "$(date -Iseconds) starting"
wave "prepare replay 1 shared" "collect dagger 1 shared" "collect expert 1 shared" "collect expert 2 shared"
wave "fit dagger 1 71" "fit dagger 1 72" "fit dagger 1 73" "fit expert 1 71"
wave "collect dagger 2 71" "collect dagger 2 72" "collect dagger 2 73" "fit expert 1 72"
wave "fit dagger 2 71" "fit dagger 2 72" "fit dagger 2 73" "fit expert 1 73"
wave "fit expert 2 71" "fit expert 2 72" "fit expert 2 73" "eval initial 1 shared"
for b in 1 2 3; do
    wave "eval dagger $b 71" "eval dagger $b 72" "eval dagger $b 73" "eval initial $b shared"
    wave "eval expert $b 71" "eval expert $b 72" "eval expert $b 73" "eval teacher $b shared"
done
date -Iseconds > finished.txt
