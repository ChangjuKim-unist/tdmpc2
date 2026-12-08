#!/usr/bin/env bash
# Design 44 driver on gpu1: identify three new fault logs, fit FT/consensus dynamics, then 30 paired evaluations.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
mkdir -p checkpoints/models checkpoints/students
for s in 71 72 73; do for k in est nom orc; do
    src=/mnt/newssd/cjkim/td/d43/irg2/checkpoints/students/d43_${k}_$s
    [[ -d checkpoints/students/d43_${k}_$s ]] || cp -R "$src" checkpoints/students/
    cmp "$src/params.pkl" "checkpoints/students/d43_${k}_$s/params.pkl"
done; done
wave() {
    local gpu=0 ret=0; local -a pids=() args=()
    for job in "$@"; do
        read -ra args <<< "$job"
        bash scripts/d44_job.sh "$gpu" "${args[@]}" & pids+=("$!"); gpu=$((gpu+1))
    done
    for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
    if ((ret)); then echo "$(date -Iseconds) FAILED: $*"; return 1; fi
    echo "$(date -Iseconds) finished: $*"
}
wave "ident 15" "ident 16" "ident 17"
python3 - <<'PY'
import json, sys
bad = []
for log in (15, 16, 17):
    e = json.load(open(f"id{log}/estimate.json"))
    print("estimate", log, e["estimated_alpha"], e["heldout_ratio"], flush=True)
    if abs(e["estimated_alpha"] - 0.3) > 1e-9:
        bad.append(log)
if bad:
    print("registered stop: estimate differs from 0.3 on logs", bad, flush=True)
    sys.exit(3)
PY
wave "train ft 15" "train mixed 15" "train ft 16" "train mixed 16"
wave "train ft 17" "train mixed 17"
date -Iseconds > identified.txt
for log in 15 16 17; do
    wave "eval irg3 $log" "eval ft $log" "eval fallback $log" "eval nominal_mppi $log"
    wave "eval nominal_student $log" "eval irg2 $log" "eval ungated $log" "eval oracle_student $log"
done
wave "eval irg3_repaired 15" "eval irg3_repaired 16" "eval irg3_repaired 17" "eval ungated_repaired 15"
wave "eval ungated_repaired 16" "eval ungated_repaired 17"
date -Iseconds > finished.txt
