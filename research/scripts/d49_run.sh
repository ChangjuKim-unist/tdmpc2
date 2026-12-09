#!/usr/bin/env bash
# Design 49 driver on gpu1 (actual cap 30%, logs 24-29). Waits for design 48, then
# stage A: headroom check, fixed-30% students (design 43) vs the DR student, no new training;
# stage B (only if stage A passes): new fault logs, calibrated identification, FT mixed, narrow-DR retraining,
# IRG-v5 and the actual-100% diagnostic. One Isaac job per GPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
until [[ -s /mnt/newssd/cjkim/td/d48/run/finished.txt ]]; do sleep 60; done
echo "$(date -Iseconds) design 48 finished; starting"
d46=/mnt/newssd/cjkim/td/d46/run
LOGS=(24 25 26 27 28 29)
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students logs
for log in "${LOGS[@]}"; do mkdir -p "logs/test_$log"; done  # created by us before any docker mount of /fault
slot() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d46_slot.sh "$n"; }
for name in d43_dr_71 d43_dr_72 d43_dr_73 d43_dr_74 d43_dr_75 d43_dr_76 d43_est_71 d43_est_72 d43_est_73; do
    [[ -d checkpoints/students/$name ]] || cp -R "$d46/checkpoints/students/$name" checkpoints/students/
    cmp "$d46/checkpoints/students/$name/params.pkl" "checkpoints/students/$name/params.pkl"
done

# ---- stage A ----
jobs=()
for log in "${LOGS[@]}"; do for arm in est30 dr_student; do jobs+=("scripts/d49_job.sh eval $arm $log"); done; done
slot 4 "${jobs[@]}"
python3 - <<'PY' | tee stageA.txt
import json, math
logs = (24, 25, 26, 27, 28, 29)
def load(arm, log):
    return json.load(open(f"eval/{log}/{arm}/planner_eval.json"))["rows"]
d, falls = [], {"est30": 0, "dr_student": 0}
for log in logs:
    a, b = load("est30", log), load("dr_student", log)
    assert [r["planner_seed"] for r in a] == [r["planner_seed"] for r in b]
    d.append(sum(r["first_return"] for r in a) / len(a) - sum(r["first_return"] for r in b) / len(b))
    falls["est30"] += sum(r["active_falls"] for r in a); falls["dr_student"] += sum(r["active_falls"] for r in b)
m = sum(d) / len(d); sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)); half = 2.5706 * sd / math.sqrt(len(d))
out = dict(diff=d, mean=m, lo=m - half, hi=m + half, falls=falls, passed=m - half > 0)
json.dump(out, open("stageA.json", "w"), indent=2)
print(json.dumps(out))
PY
passed=$(python3 -c "import json;print(int(json.load(open('stageA.json'))['passed']))")
if [[ $passed != 1 ]]; then date -Iseconds > stageA_failed.txt; echo "$(date -Iseconds) stage A not passed: stop"; exit 0; fi
date -Iseconds > stageA_passed.txt

# ---- stage B ----
for f in "$d46"/logs/cal_*; do
    n=$(basename "$f"); mkdir -p "logs/$n"; cp "$f/estimate.json" "$f/truth.txt" "logs/$n/"
done
jobs=()
for log in "${LOGS[@]}"; do jobs+=("scripts/d46_ident.sh test_$log 0.3 $log"); done
slot 4 "${jobs[@]}" || true
missing=$(for log in "${LOGS[@]}"; do [[ -s logs/test_$log/estimate.json ]] || echo "test_$log"; done)
if [[ -n $missing ]]; then echo "$(date -Iseconds) missing logs: $missing"; exit 1; fi
docker run --rm --init -e PYTHONDONTWRITEBYTECODE=1 -v "$root/scripts:/experiment:ro" -v "$root/logs:/logs:ro" -v "$root:/out" \
    simdist:latest python /experiment/d46_calibrate.py /logs --output /out/calibration.json | tee stageB_ident.txt
jobs=()
for log in "${LOGS[@]}"; do jobs+=("scripts/d46_job.sh train mixed $log"); done
slot 4 "${jobs[@]}"
echo "$(date -Iseconds) finished FT mixed dynamics"
mapfile -t retrain < <(python3 - <<'PY'
import json
c = json.load(open("calibration.json"))
w = 2 * c["cv_error"][c["chosen"]]
groups = {}
for r in c["test"]:
    if r["accepted"]:
        groups.setdefault(round(r["retrain_cap"], 2), []).append(71 + int(r["name"].split("_")[1]) - 24)
for v, seeds in sorted(groups.items()):
    print(f"scripts/d49_retrain.sh {max(0.1, v - w):.2f} {min(1.0, v + w):.2f} " + " ".join(map(str, seeds)))
PY
)
printf '%s\n' "${retrain[@]}" > retrain_jobs.txt
if ((${#retrain[@]})); then slot 4 "${retrain[@]}"; fi
echo "$(date -Iseconds) finished retraining"
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
jobs=()
for log in "${LOGS[@]}"; do for arm in irg5 irg5_repaired dr_student_repaired; do jobs+=("scripts/d49_job.sh eval $arm $log"); done; done
slot 4 "${jobs[@]}"
date -Iseconds > finished.txt
