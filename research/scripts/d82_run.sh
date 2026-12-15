#!/usr/bin/env bash
# Design 82 driver (in /mnt/newssd/cjkim/td/d82/run; scripts = design-81 run scripts + d81p_eval.py, d81p_ev_job.sh + d82_*):
# for each distinct design-80 corrected size c, PPO seeds 2-4 of the design-81 skewed retraining U(c, c + 0.10) (seed 1 = the
# design-81 students d81_k*), then every candidate (a) validated at c under the nuisance-DR centre (friction 0.7, added mass 1.0 kg,
# no delay; seed offset 2000; no knowledge of the true cap or the test nuisance) and (b) tested at actual cap 0.37 in each session's
# condition (original seeds); the report selects per range the candidate with the fewest validation falls (ties: higher return).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
D80=/mnt/newssd/cjkim/td/d80/run
D81=/mnt/newssd/cjkim/td/d81/run
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
TEST_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
VAL_NUISANCE="friction=0.7,add_mass=1.0,delay=0"
echo "$D67_NDR" > ndr.txt; echo "test $TEST_NUISANCE" > nuisance.txt; echo "validation $VAL_NUISANCE" >> nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
cp "$D80/identification.json" d80_identification.json
sha256sum scripts/d82_* scripts/d81_* scripts/d81p_eval.py scripts/d81p_ev_job.sh scripts/d79_* scripts/d67_retrain.sh \
    scripts/d67_stage.sh scripts/d45_expert.py d80_identification.json > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
echo "$(date -Iseconds) design 82 starting"
S="71 72 73 74 75 76"
mapfile -t centres < <(python3 -c "
import json
print('\n'.join(sorted({f\"{s['centre']:.2f}\" for s in json.load(open('d80_identification.json')).values() if 'centre' in s})))")
mkdir -p checkpoints/students
jobs=()
for c in "${centres[@]}"; do
    k=$(python3 -c "print(f'{round($c * 100):03d}')"); hi=$(python3 -c "print(f'{$c + 0.10:.2f}')")
    for u in $S; do
        [[ -d checkpoints/students/d81_k${k}_$u ]] || cp -R "$D81/checkpoints/students/d81_k${k}_$u" checkpoints/students/
        cmp "$D81/checkpoints/students/d81_k${k}_$u/params.pkl" "checkpoints/students/d81_k${k}_$u/params.pkl" || exit 1
    done
    for p in 2 3 4; do jobs+=("scripts/d81_retrain_seed.sh $p $c $hi d82_k${k}_p$p $S"); done
done
printf '%s\n' "${jobs[@]}" > retrain.txt
slot "${jobs[@]}"
echo "$(date -Iseconds) finished retraining"
for c in "${centres[@]}"; do
    k=$(python3 -c "print(f'{round($c * 100):03d}')"); hi=$(python3 -c "print(f'{round(($c + 0.10) * 100):03d}')")
    for p in 2 3 4; do
        grep -q "D81 PPO seed $p" d82_k${k}_p${p}_${k}_${hi}/dr/train.*.log || { echo "PPO seed check failed for k$k p$p"; exit 1; }
        for u in $S; do test -s "checkpoints/students/d82_k${k}_p${p}_$u/params.pkl" || exit 1; done
    done
done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t vals < <(for c in "${centres[@]}"; do k=$(python3 -c "print(f'{round($c * 100):03d}')")
    for cand in d81_k$k d82_k${k}_p2 d82_k${k}_p3 d82_k${k}_p4; do for u in 0 1 2 3 4 5; do
        echo "scripts/d81p_ev_job.sh $cand n $c $u 2000"; done; done; done)
export D66_NUISANCE="$VAL_NUISANCE"
slot "${vals[@]}"
echo "$(date -Iseconds) finished validation"
mapfile -t tests < <(python3 - <<'PY'
import json
r = json.load(open("d80_identification.json"))
out = set()
for s in r.values():
    if "centre" not in s:
        continue
    k = f"{round(s['centre'] * 100):03d}"
    for cand in (f"d81_k{k}", f"d82_k{k}_p2", f"d82_k{k}_p3", f"d82_k{k}_p4"):
        out |= {f"scripts/d79_ev_job.sh {cand} {s['cond']} 0.37 {u}" for u in range(6)}
print("\n".join(sorted(out)))
PY
)
export D66_NUISANCE="$TEST_NUISANCE"
slot "${tests[@]}"
echo "$(date -Iseconds) finished tests"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d79/run:/d79:ro -v "$D80:/d80:ro" -v "$D81:/d81:ro" -w /run/scripts \
    simdist:latest python d82_report.py /run /d79 /d80 /d81 /run/report > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
