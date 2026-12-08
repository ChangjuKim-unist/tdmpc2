#!/usr/bin/env bash
# Design 45 driver: DR expert -> BC -> DAgger (same budgets as the identified student), then paired evaluation.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
for stage in train export record process fit; do
    bash scripts/d45_stage.sh 0 "$stage"
    echo "$(date -Iseconds) finished stage $stage"
done
mkdir -p dagger/scripts
cp scripts/d41_collect.py scripts/d41_train.py scripts/d41_job.sh scripts/d37_eval.py dagger/scripts/
export D41_SRC="$root/dr" D41_CAP=dr D41_WM=go1_paper:368920
d=dagger/scripts/d41_job.sh
dwave() { local -a jobs=(); for j in "$@"; do jobs+=("$d $j"); done; wave2 "${jobs[@]}"; }
wave2() {
    local gpu=0 ret=0; local -a pids=() args=()
    for job in "$@"; do
        read -ra args <<< "$job"
        bash "${args[0]}" "$gpu" "${args[@]:1}" & pids+=("$!"); gpu=$((gpu+1))
    done
    for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
    if ((ret)); then echo "$(date -Iseconds) FAILED: $*"; return 1; fi
    echo "$(date -Iseconds) finished: $*"
}
dwave "prepare replay 1 shared" "collect dagger 1 shared"
dwave "fit dagger 1 71" "fit dagger 1 72" "fit dagger 1 73"
dwave "collect dagger 2 71" "collect dagger 2 72" "collect dagger 2 73"
dwave "fit dagger 2 71" "fit dagger 2 72" "fit dagger 2 73"
mkdir -p checkpoints/models checkpoints/students
for s in 71 72 73; do
    src=dagger/checkpoints/students/d41_dagger_${s}_r2
    [[ -d checkpoints/students/d43_dr_$s ]] || cp -R "$src" "checkpoints/students/d43_dr_$s"
    cmp "$src/params.pkl" "checkpoints/students/d43_dr_$s/params.pkl"
done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
e=scripts/d45_job.sh
wave2 "$e dr_student 15" "$e dr_student 16" "$e dr_student 17" "$e dr_teacher 15"
wave2 "$e dr_student_repaired 15" "$e dr_student_repaired 16" "$e dr_student_repaired 17" "$e dr_teacher 16"
wave2 "$e dr_teacher 17"
date -Iseconds > finished.txt
