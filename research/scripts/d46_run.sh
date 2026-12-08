#!/usr/bin/env bash
# Design 46 driver on gpu1. Stage 1: calibration and test logs, estimator choice. Stage 2 (only if stage 1 passes):
# FT mixed dynamics, retraining per identified cap, DR seeds 74-76, then 30 paired evaluations.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
SLOTS_IDENT=${SLOTS_IDENT:-8}
SLOTS_EVAL=${SLOTS_EVAL:-4}
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p logs checkpoints/students checkpoints/models
slot() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d46_slot.sh "$n"; }

# ---- stage 1 ----
jobs=()
i=0
for cap in 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.70 0.80 0.90 1.00; do
    tag=$(printf '%03d' "$(python3 -c "print(round($cap*100))")")
    jobs+=("scripts/d46_ident.sh cal_${tag}_$((501+i)) $cap $((501+i))" "scripts/d46_ident.sh cal_${tag}_$((601+i)) $cap $((601+i))")
    i=$((i+1))
done
for log in 18 19 20 21 22 23; do jobs+=("scripts/d46_ident.sh test_$log 0.4 $log"); done
slot "$SLOTS_IDENT" "${jobs[@]}" || true
missing=$(for j in "${jobs[@]}"; do read -ra a <<< "$j"; [[ -s logs/${a[1]}/estimate.json ]] || echo "${a[1]}"; done)
if [[ -n $missing ]]; then echo "$(date -Iseconds) missing logs: $missing"; exit 1; fi
echo "$(date -Iseconds) finished stage 1 logs"
docker run --rm --init -e PYTHONDONTWRITEBYTECODE=1 -v "$root/scripts:/experiment:ro" -v "$root/logs:/logs:ro" -v "$root:/out" \
    simdist:latest python /experiment/d46_calibrate.py /logs --output /out/calibration.json | tee stage1.txt
passed=$(python3 -c "import json;print(int(json.load(open('calibration.json'))['stage1_passed']))")
if [[ $passed != 1 ]]; then date -Iseconds > stage1_failed.txt; echo "$(date -Iseconds) stage 1 not passed: stop"; exit 0; fi
date -Iseconds > stage1_passed.txt

# ---- stage 2 ----
for s in 71 72 73; do
    for pair in "d43_est_$s:/mnt/newssd/cjkim/td/d43/irg2/checkpoints/students" "d43_dr_$s:/mnt/newssd/cjkim/td/d45/drs/checkpoints/students"; do
        name=${pair%%:*}; src="${pair#*:}/$name"
        [[ -d checkpoints/students/$name ]] || cp -R "$src" checkpoints/students/
        cmp "$src/params.pkl" "checkpoints/students/$name/params.pkl"
    done
done
slot 4 "scripts/d46_job.sh train mixed 18" "scripts/d46_job.sh train mixed 19" "scripts/d46_job.sh train mixed 20" \
    "scripts/d46_job.sh train mixed 21" "scripts/d46_job.sh train mixed 22" "scripts/d46_job.sh train mixed 23"
echo "$(date -Iseconds) finished FT mixed dynamics"
mapfile -t retrain < <(python3 - <<'PY'
import json
rows = json.load(open("calibration.json"))["test"]
groups = {}
for r in rows:
    if r["accepted"]:
        groups.setdefault(f'{r["retrain_cap"]:.2f}', []).append(71 + int(r["name"].split("_")[1]) - 18)
for value, seeds in sorted(groups.items()):
    print("scripts/d46_retrain.sh " + value + " " + " ".join(map(str, seeds)))
PY
)
printf '%s\n' "${retrain[@]}" > retrain_jobs.txt
jobs=("scripts/d46_drseeds.sh" "${retrain[@]}")
slot 4 "${jobs[@]}"
echo "$(date -Iseconds) finished retraining"
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
jobs=()
for log in 18 19 20 21 22 23; do
    for arm in irg4 dr_student irg3 irg4_repaired dr_student_repaired; do jobs+=("scripts/d46_job.sh eval $arm $log"); done
done
slot "$SLOTS_EVAL" "${jobs[@]}"
date -Iseconds > finished.txt
