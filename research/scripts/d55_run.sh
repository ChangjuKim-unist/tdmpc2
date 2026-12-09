#!/usr/bin/env bash
# Design 55 driver on gpu1: calibrated leg-severity identification (stage 1) and IRG-v7c on design-54 logs 36-41 (stage 2).
# One Isaac job per GPU (d54_slot.sh). Comparators are design 54's evaluations (not rerun).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
d54=/mnt/newssd/cjkim/td/d54/run
d53=/mnt/newssd/cjkim/td/d53/run
exec 9>driver.lock
flock -n 9
echo "$(date -Iseconds) design 55 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students logs train
LOGS=(36 37 38 39 40 41)
for log in "${LOGS[@]}"; do
    mkdir -p "logs/test_$log" "own/$log"
    for s in s03 s06; do [[ -d logs/test_$log/$s ]] || cp -R "$d54/logs/test_$log/$s" "logs/test_$log/"; done
    cmp "$d54/logs/test_$log/s03/observations.npz" "logs/test_$log/s03/observations.npz"
    cmp "$d54/logs/test_$log/s06/observations.npz" "logs/test_$log/s06/observations.npz"
    cp -n "$d54/logs/test_$log/estimate.json" "logs/test_$log/d54_estimate.json"
    [[ -d train/$log ]] || cp -R "$d54/train/$log" train/
done
for seed in 71 72 73 74 75 76; do
    name=d53_orc_$seed; src=$d53/checkpoints/students/$name
    [[ -d checkpoints/students/$name ]] || cp -R "$src" checkpoints/students/
    cmp "$src/params.pkl" "checkpoints/students/$name/params.pkl"
done
pool() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d54_slot.sh; }
# Stage 1: calibration logs (FL, known K_p scale), seed sets A 551-555 and B 561-565.
ks=(0 0.25 0.5 0.75 1)
jobs=()
for i in 0 1 2 3 4; do
    k=${ks[$i]}; tag=$(python3 -c "print(f'{round(100*$k):03d}')")
    for seed in $((551 + i)) $((561 + i)); do jobs+=("scripts/d55_calib.sh calib_FL${tag}_$seed FL:$k $seed"); done
done
pool 4 "${jobs[@]}" || true
echo "$(date -Iseconds) finished calibration logs"
# The host python has no numpy (execution record 2026-12-10); run the calibration in the simulation image.
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d55_calibrate.py /run | tee stage1.txt
# Diagnostic: true-fault student on logs 36-41 (runs whatever the stage-1 verdict).
diag=(); for log in "${LOGS[@]}"; do diag+=("scripts/d55_job.sh eval oracle_student $log"); done
if ! grep -q "stage 1 PASS" stage1.txt; then
    pool 4 "${diag[@]}" || true
    echo "$(date -Iseconds) stage 1 failed; stage 2 not run"
    date -Iseconds > finished.txt
    exit 0
fi
mapfile -t retrain < <(python3 - <<'PY'
import json
groups = {}
for log in range(36, 42):
    e = json.load(open(f"logs/test_{log}/estimate.json"))
    if e["accepted"]:
        groups.setdefault((e["estimated_leg"], e["estimated_k"]), []).append(71 + log - 36)
for (leg, k), seeds in sorted(groups.items()):
    lo, hi = max(0.0, k - 0.05), min(1.0, k + 0.05)
    print(f"scripts/d53_teacher.sh {leg}{round(100*k):03d} dr:{leg}:{lo:.2f},{hi:.2f} d55_ndr " + " ".join(map(str, seeds)))
PY
)
printf '%s\n' "${retrain[@]}" > retrain_jobs.txt
( pool 2 "${diag[@]}" || true; echo "$(date -Iseconds) finished true-fault student diagnostic" ) &
a=$!
(
    if ((${#retrain[@]})); then pool 2 "${retrain[@]}"; fi
    echo "$(date -Iseconds) finished retraining"
    rec=(); for log in "${LOGS[@]}"; do [[ $(python3 -c "import json;print(int(json.load(open('logs/test_$log/estimate.json'))['accepted']))") == 1 ]] && rec+=("scripts/d55_job.sh record $log"); done
    if ((${#rec[@]})); then pool 4 "${rec[@]}" || true; fi
    echo "$(date -Iseconds) finished own records"
    ev=(); for log in "${LOGS[@]}"; do for arm in irg7c irg7c_repaired; do ev+=("scripts/d55_job.sh eval $arm $log"); done; done
    pool 4 "${ev[@]}" || true
    echo "$(date -Iseconds) finished IRG-v7c evals"
) &
b=$!
wait $a; wait $b
date -Iseconds > finished.txt
