#!/usr/bin/env bash
# Design 64 driver on gpu1: IRG-v7c on the uniform gain loss (every joint's K_p scaled), Go1 simulation.
# Stage 0 severity/eligibility, stage 1 two-family identification + uniform calibration, stage 2 retraining (design-62 teachers:
# task-matched + reset hold, design-58 distillation), FT dynamics, own records and 48 evaluations. One Isaac job per GPU.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
echo "$(date -Iseconds) design 64 starting"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/*.py scripts/*.sh > sources.sha256
mkdir -p checkpoints/models checkpoints/students logs train own
for name in d43_nom_71 d43_nom_72 d43_nom_73; do
    src=/mnt/newssd/cjkim/td/d44/irg3/checkpoints/students/$name
    [[ -d checkpoints/students/$name ]] || cp -R "$src" checkpoints/students/
    cmp "$src/params.pkl" "checkpoints/students/$name/params.pkl"
done
pool() { local n=$1; shift; printf '%s\n' "$@" | xargs -P "$n" -L 1 bash scripts/d54_slot.sh; }
pyj() { docker run --rm -i -v "$root:/run" -w /run simdist:latest python "$@"; }  # host python has no numpy

# Stage 0: severity ladder 0.35 -> (0.2 if MPPI rarely falls, 0.5 if it cannot complete the walking time), logs 42-47 then 48-53.
eligible() {  # prints "ok", "mild" or "stand"
    pyj - "$@" <<'PY'
import json, sys
logs = sys.argv[1:]
falls = secs = 0.0; complete = True
for log in logs:
    for s in ("s03", "s06"):
        m = json.load(open(f"logs/test_{log}/{s}/summary.json"))
        complete &= m["active_seconds"] >= 150.0 - 1e-6
        falls += m["active_falls"]; secs += m["active_seconds"]
rate = falls / max(secs, 1e-9) * 60
print("stand" if not complete else ("ok" if rate >= 1.0 else "mild"), f"{rate:.2f}", file=sys.stderr)
print("stand" if not complete else ("ok" if rate >= 1.0 else "mild"))
PY
}
K=0.35; LOGS=(42 43 44 45 46 47)
for attempt in 1 2; do
    export D53_LEG="ALL:$K"
    jobs=(); for log in "${LOGS[@]}"; do jobs+=("scripts/d64_ident.sh test_$log $log"); done
    pool 4 "${jobs[@]}" || true
    unset D53_LEG
    status=$(eligible "${LOGS[@]}" 2>> stage0.txt || echo error)
    echo "attempt $attempt K=$K logs ${LOGS[*]}: $status" | tee -a stage0.txt
    [[ $status == ok ]] && break
    if ((attempt == 2)); then echo "$(date -Iseconds) stage 0 failed"; date -Iseconds > finished.txt; exit 0; fi
    if [[ $status == mild ]]; then K=0.2; else K=0.5; fi
    LOGS=(48 49 50 51 52 53)
done
printf '%s\n' "$K" > severity.txt; printf '%s\n' "${LOGS[@]}" > test_logs.txt
export D64_TRUE=$K D64_LOGS=$(IFS=,; echo "${LOGS[*]}")
echo "$(date -Iseconds) stage 0: K=$K logs $D64_LOGS"

# Stage 1: uniform calibration logs (A 641-645, B 651-655), two-family scores of the design-54 leg logs (diagnostic).
jobs=()
ks=(0.2 0.35 0.5 0.75 1)
for i in 0 1 2 3 4; do
    k=${ks[$i]}; tag=$(printf '%03d' "$(python3 -c "print(round(100*$k))")")
    for seed in $((641 + i)) $((651 + i)); do jobs+=("scripts/d64_calib.sh calib_ALL${tag}_$seed ALL:$k $seed"); done
done
for log in 36 37 38 39 40 41; do jobs+=("scripts/d64_rescore.sh $log"); done
pool 4 "${jobs[@]}" || true
echo "$(date -Iseconds) finished calibration logs"
pyj scripts/d64_calibrate.py /run --truth "$K" --logs "${LOGS[@]}" | tee stage1.txt
grep -q "stage 1 PASS" stage1.txt || { echo "$(date -Iseconds) stage 1 failed"; date -Iseconds > finished.txt; exit 0; }

# Stage 2: FT dynamics, teachers (one per rounded uniform estimate, and the drmix DR teacher), distillation, records, evals.
jobs=(); for log in "${LOGS[@]}"; do jobs+=("scripts/d46_job.sh train ft $log" "scripts/d46_job.sh train mixed $log"); done
pool 4 "${jobs[@]}"
echo "$(date -Iseconds) finished FT dynamics"
mapfile -t groups < <(pyj - "${LOGS[@]}" <<'PY'
import json, sys
groups = {}
for i, log in enumerate(sys.argv[1:]):
    e = json.load(open(f"logs/test_{log}/estimate.json"))
    if e["accepted"]:
        groups.setdefault((e["estimated_leg"], round(e["estimated_k"] * 20) / 20), []).append(71 + i)
for (leg, k), seeds in sorted(groups.items()):
    lo, hi = max(0.0, k - 0.05), min(1.0, k + 0.05)
    print(f"{leg}{round(100*k):03d} dr:{leg}:{lo:.2f},{hi:.2f} " + " ".join(map(str, seeds)))
PY
)
printf '%s\n' "${groups[@]}" > retrain_groups.txt
teachers=("scripts/d62_teacher.sh mix drmix")
for g in "${groups[@]}"; do read -r name spec _ <<< "$g"; teachers+=("scripts/d62_teacher.sh $name $spec"); done
pool 4 "${teachers[@]}"
echo "$(date -Iseconds) finished teachers"
dfiles=(d41_collect.py d41_train.py d53_dagger_job.sh d53_collect.py d53_legpatch.py leg_fault.py d37_eval.py)
shared=("scripts/d62_chain.sh mix drmix d64_dr shared")
chains=(); for s in 71 72 73 74 75 76; do chains+=("scripts/d62_chain.sh mix drmix d64_dr $s"); done
for g in "${groups[@]}"; do
    read -r name spec seeds <<< "$g"
    shared+=("scripts/d62_chain.sh $name $spec d64_ndr shared")
    for s in $seeds; do chains=("scripts/d62_chain.sh $name $spec d64_ndr $s" "${chains[@]}"); done
done
for d in teacher_*; do
    ret="$d/dagger"
    test -s "$ret/checkpoints/students/d39_student/params.pkl"
    mkdir -p "$ret/scripts" "$ret/checkpoints/models"
    cp -n "${dfiles[@]/#/scripts/}" "$ret/scripts/"
    for f in "${dfiles[@]}"; do cmp "scripts/$f" "$ret/scripts/$f"; done
done
pool 4 "${shared[@]}"
pool 4 "${chains[@]}" || true
echo "$(date -Iseconds) finished students"
jobs=(); for log in "${LOGS[@]}"; do jobs+=("scripts/d64_job.sh record $log"); done
pool 4 "${jobs[@]}" || true
echo "$(date -Iseconds) finished own records"
ev=(); for log in "${LOGS[@]}"; do for arm in irg7 irg7_repaired dr_student dr_student_repaired ft fallback nominal_student nominal_mppi; do
    ev+=("scripts/d64_job.sh eval $arm $log"); done; done
pool 4 "${ev[@]}" || true
echo "$(date -Iseconds) finished evals"
date -Iseconds > finished.txt
