#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
branch=$1
case "$branch" in student|prior_init) ;; *) exit 2;; esac
trial=scripts/d39_trial.sh
if [[ $branch == student ]]; then
    echo "START separate behavior cloning $(date -Iseconds)"
    bash "$trial" 0 estimated 0.3 fit 1 &
    fit_pid=$!
fi
run_block() {
    local gpu=$1 cap=$2 block=$3
    for mode in expert prior_only default; do
        echo "START cap=$cap block=$block $mode $(date -Iseconds)"
        bash "$trial" "$gpu" estimated "$cap" "$mode" "$block" || return 1
    done
    if [[ $branch == student ]]; then
        test -s b1/cap03/estimated/fit/finished.txt || return 1
        modes=(student_only student_planner)
    else
        modes=(prior_init)
    fi
    for mode in "${modes[@]}"; do
        echo "START cap=$cap block=$block $mode $(date -Iseconds)"
        bash "$trial" "$gpu" estimated "$cap" "$mode" "$block" || return 1
    done
}
pids=()
run_block 1 0.4 2 & pids+=("$!")
run_block 2 0.3 3 & pids+=("$!")
run_block 3 0.4 3 & pids+=("$!")
status=0
if [[ $branch == student ]]; then wait "$fit_pid" || status=1; fi
if [[ $status == 0 ]]; then run_block 0 0.3 2 & pids+=("$!"); fi
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ $status == 0 ]]; then date -Iseconds > followup-finished.txt; fi
exit "$status"
