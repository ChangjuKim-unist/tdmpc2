#!/usr/bin/env bash
# Design 54 driver on gpu1: full IRG-v7 on the one-leg fault (FL K_p = 0), logs 36-41. One Isaac job per GPU (d54_slot.sh).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
echo "$(date -Iseconds) design 54 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students logs
LOGS=(36 37 38 39 40 41)
for log in "${LOGS[@]}"; do mkdir -p "logs/test_$log" "own/$log"; done
for name in d53_dr_71 d53_dr_72 d53_dr_73 d53_dr_74 d53_dr_75 d53_dr_76; do
    src=/mnt/newssd/cjkim/td/d53/run/checkpoints/students/$name
    [[ -d checkpoints/students/$name ]] || cp -R "$src" checkpoints/students/
    cmp "$src/params.pkl" "checkpoints/students/$name/params.pkl"
done
for name in d43_nom_71 d43_nom_72 d43_nom_73; do
    src=/mnt/newssd/cjkim/td/d44/irg3/checkpoints/students/$name
    [[ -d checkpoints/students/$name ]] || cp -R "$src" checkpoints/students/
    cmp "$src/params.pkl" "checkpoints/students/$name/params.pkl"
done
pool() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d54_slot.sh; }
export D53_LEG=FL:0
jobs=(); for log in "${LOGS[@]}"; do jobs+=("scripts/d54_ident.sh test_$log $log"); done
pool 4 "${jobs[@]}" || true
missing=$(for log in "${LOGS[@]}"; do [[ -s logs/test_$log/estimate.json ]] || echo "test_$log"; done)
if [[ -n $missing ]]; then echo "$(date -Iseconds) missing logs: $missing"; exit 1; fi
unset D53_LEG
python3 - <<'PY' | tee ident.txt
import json
for log in range(36, 42):
    e = json.load(open(f"logs/test_{log}/estimate.json"))
    print(log, e["estimated_leg"], e["estimated_k"], round(e["heldout_ratio"], 4), e["accepted"])
PY
jobs=(); for log in "${LOGS[@]}"; do jobs+=("scripts/d46_job.sh train ft $log" "scripts/d46_job.sh train mixed $log"); done
pool 4 "${jobs[@]}"
echo "$(date -Iseconds) finished FT dynamics"
mapfile -t retrain < <(python3 - <<'PY'
import json
groups = {}
for log in range(36, 42):
    e = json.load(open(f"logs/test_{log}/estimate.json"))
    if e["accepted"]:
        groups.setdefault((e["estimated_leg"], e["estimated_k"]), []).append(71 + log - 36)
for (leg, k), seeds in sorted(groups.items()):
    lo, hi = max(0.0, k - 0.05), min(1.0, k + 0.05)
    print(f"scripts/d53_teacher.sh {leg}{round(100*k):03d} dr:{leg}:{lo:.2f},{hi:.2f} d54_ndr " + " ".join(map(str, seeds)))
PY
)
printf '%s\n' "${retrain[@]}" > retrain_jobs.txt
# Pool A: comparators that do not need retraining. Pool B: retraining, own records, IRG-v7 evals.
comparators=()
for log in "${LOGS[@]}"; do for arm in dr_student ft fallback nominal_student nominal_mppi dr_student_repaired; do comparators+=("scripts/d54_job.sh eval $arm $log"); done; done
( pool 2 "${comparators[@]}" || true; echo "$(date -Iseconds) finished comparators" ) &
a=$!
(
    if ((${#retrain[@]})); then pool 2 "${retrain[@]}"; fi
    echo "$(date -Iseconds) finished retraining"
    rec=(); for log in "${LOGS[@]}"; do [[ $(python3 -c "import json;print(int(json.load(open('logs/test_$log/estimate.json'))['accepted']))") == 1 ]] && rec+=("scripts/d54_job.sh record $log"); done
    if ((${#rec[@]})); then pool 2 "${rec[@]}" || true; fi
    echo "$(date -Iseconds) finished own records"
    ev=(); for log in "${LOGS[@]}"; do for arm in irg7 irg7_repaired; do ev+=("scripts/d54_job.sh eval $arm $log"); done; done
    pool 2 "${ev[@]}" || true
    echo "$(date -Iseconds) finished IRG-v7 evals"
) &
b=$!
wait $a; wait $b
date -Iseconds > finished.txt
