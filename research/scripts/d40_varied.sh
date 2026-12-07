#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
prev=/mnt/newssd/cjkim/td/d39/go1prior01
trial=scripts/d39_trial.sh
student=checkpoints/students/d39_student
mkdir -p by_arm/estimated/checkpoints/students
if [[ ! -d "by_arm/estimated/$student" ]]; then cp -r "$prev/$student" by_arm/estimated/checkpoints/students/; fi
(cd "by_arm/estimated/$student" && sha256sum --quiet -c "$prev/b1/cap03/estimated/fit/student.sha256")

lane() {
    local gpu=$1 cap=$2 block=$3
    case "$gpu" in
        0) bash "$trial" "$gpu" nominal 0.4 fit 4 || return 1 ;;
        1) bash "$trial" "$gpu" oracle 0.4 fit 4 || return 1 ;;
    esac
    for method in expert prior_only student_only; do
        echo "START $cap b$block estimated $method $(date -Iseconds)"
        bash "$trial" "$gpu" estimated "$cap" "$method" "$block" || return 1
    done
    local arm=oracle method=student_planner
    if [[ $cap == 0.3 ]]; then arm=nominal; method=default; fi
    test -s "b4/cap04/$arm/fit/finished.txt" || return 1
    echo "START 0.4 b$block $arm student_only $(date -Iseconds)"
    bash "$trial" "$gpu" "$arm" 0.4 student_only "$block" || return 1
    echo "START 0.4 b$block estimated $method $(date -Iseconds)"
    bash "$trial" "$gpu" estimated 0.4 "$method" "$block" || return 1
}
# Checkpoint fits finish during the first evaluation on the other lanes.
pids=()
lane 0 0.3 4 & pids+=("$!")
lane 1 0.3 5 & pids+=("$!")
lane 2 0.4 4 & pids+=("$!")
lane 3 0.4 5 & pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ $status == 0 ]]; then date -Iseconds > finished.txt; fi
exit "$status"
