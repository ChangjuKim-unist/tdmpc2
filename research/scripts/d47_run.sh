#!/usr/bin/env bash
# Design 47 driver on gpu1: copy the design-46 inputs, retrain a narrow-DR student (theta-hat +- 2 x CV error),
# then 24 paired evaluations (IRG-v5 and the DR student, actual 40% and 100%), one Isaac job per GPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
d46=/mnt/newssd/cjkim/td/d46/run
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p logs checkpoints/students checkpoints/models
slot() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d46_slot.sh "$n"; }
[[ -s calibration.json ]] || cp "$d46/calibration.json" .
[[ -d train ]] || cp -R "$d46/train" .
for log in 18 19 20 21 22 23; do [[ -d logs/test_$log ]] || cp -R "$d46/logs/test_$log" logs/; done
for s in 71 72 73 74 75 76; do
    [[ -d checkpoints/students/d43_dr_$s ]] || cp -R "$d46/checkpoints/students/d43_dr_$s" checkpoints/students/
    cmp "$d46/checkpoints/students/d43_dr_$s/params.pkl" "checkpoints/students/d43_dr_$s/params.pkl"
done
read -r lo hi < <(python3 - <<'PY'
import json
c = json.load(open("calibration.json"))
caps = {round(r["retrain_cap"], 2) for r in c["test"] if r["accepted"]}
assert len(caps) == 1 and all(r["accepted"] for r in c["test"]), caps
w = 2 * c["cv_error"][c["chosen"]]
v = caps.pop()
print(f"{max(0.3, v - w):.2f} {min(1.0, v + w):.2f}")
PY
)
echo "$(date -Iseconds) narrow DR range $lo-$hi"
slot 4 "scripts/d47_retrain.sh $lo $hi 71 72 73 74 75 76"
echo "$(date -Iseconds) finished retraining"
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
jobs=()
for log in 18 19 20 21 22 23; do
    for arm in irg5 dr_student irg5_repaired dr_student_repaired; do jobs+=("scripts/d47_job.sh eval $arm $log"); done
done
slot 4 "${jobs[@]}"
date -Iseconds > finished.txt
