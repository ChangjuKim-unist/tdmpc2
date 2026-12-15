#!/usr/bin/env bash
# Design 83 driver (in /mnt/newssd/cjkim/td/d83/run; scripts = design-82 run scripts + d83_*): for the ranges whose design-82
# selection failed G2 (corrected sizes c = 0.28, 0.35, 0.36), PPO seeds 5-8 of the skewed retraining U(c, c + 0.10). Candidates per
# range = 8 (seeds 1-4 from design 82, whose students, validation and test results are copied, not re-run). New candidates are
# validated at c under the nuisance-DR centre (seed offset 2000) and tested at actual cap 0.37 in each session condition that uses
# the range (0.28: n; 0.35: n, 0; 0.36: n). The report selects per range over the 8 candidates (fewest validation falls, ties:
# higher return).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
D82=/mnt/newssd/cjkim/td/d82/run
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
TEST_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
VAL_NUISANCE="friction=0.7,add_mass=1.0,delay=0"
echo "$D67_NDR" > ndr.txt; echo "test $TEST_NUISANCE" > nuisance.txt; echo "validation $VAL_NUISANCE" >> nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
cmp "$D82/image-id.txt" image-id.txt || { echo "image differs from design 82"; exit 1; }
cp "$D82/d80_identification.json" d80_identification.json
sha256sum scripts/d83_* scripts/d82_* scripts/d81_* scripts/d81p_eval.py scripts/d81p_ev_job.sh scripts/d79_* scripts/d67_retrain.sh \
    scripts/d67_stage.sh scripts/d45_expert.py d80_identification.json > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
echo "$(date -Iseconds) design 83 starting"
S="71 72 73 74 75 76"
RANGES="0.28 0.35 0.36"
k_of() { python3 -c "print(f'{round($1 * 100):03d}')"; }
mkdir -p checkpoints/students
# copy design-82 seed 1-4 candidates (students for the record; validation and test outputs are reused as they are)
for c in $RANGES; do
    k=$(k_of $c)
    for cand in d81_k$k d82_k${k}_p2 d82_k${k}_p3 d82_k${k}_p4; do
        for u in $S; do
            [[ -d checkpoints/students/${cand}_$u ]] || cp -R "$D82/checkpoints/students/${cand}_$u" checkpoints/students/
            cmp "$D82/checkpoints/students/${cand}_$u/params.pkl" "checkpoints/students/${cand}_$u/params.pkl" || exit 1
        done
        for u in 0 1 2 3 4 5; do
            for d in "$D82/eval/$c/$u/${cand}_n_s2000" "$D82/eval/0.37/$u/${cand}_n" "$D82/eval/0.37/$u/${cand}_0"; do
                [[ -d $d ]] || continue
                rel=${d#$D82/}; mkdir -p "$(dirname "$rel")"
                [[ -d $rel ]] || cp -R "$d" "$rel"
            done
        done
    done
done
jobs=()
for c in $RANGES; do
    k=$(k_of $c); hi=$(python3 -c "print(f'{$c + 0.10:.2f}')")
    for p in 5 6 7 8; do jobs+=("scripts/d81_retrain_seed.sh $p $c $hi d83_k${k}_p$p $S"); done
done
printf '%s\n' "${jobs[@]}" > retrain.txt
slot "${jobs[@]}"
echo "$(date -Iseconds) finished retraining"
for c in $RANGES; do
    k=$(k_of $c); hi=$(python3 -c "print(f'{round(($c + 0.10) * 100):03d}')")
    for p in 5 6 7 8; do
        grep -q "D81 PPO seed $p" d83_k${k}_p${p}_${k}_${hi}/dr/train.*.log || { echo "PPO seed check failed for k$k p$p"; exit 1; }
        for u in $S; do test -s "checkpoints/students/d83_k${k}_p${p}_$u/params.pkl" || exit 1; done
    done
done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t vals < <(for c in $RANGES; do k=$(k_of $c)
    for p in 5 6 7 8; do for u in 0 1 2 3 4 5; do echo "scripts/d81p_ev_job.sh d83_k${k}_p$p n $c $u 2000"; done; done; done)
export D66_NUISANCE="$VAL_NUISANCE"
slot "${vals[@]}"
echo "$(date -Iseconds) finished validation"
mapfile -t tests < <(python3 - <<'PY'
import json
r = json.load(open("d80_identification.json"))
out = set()
for s in r.values():
    k = f"{round(s['centre'] * 100):03d}"
    if k not in ("028", "035", "036"):
        continue
    for p in (5, 6, 7, 8):
        out |= {f"scripts/d79_ev_job.sh d83_k{k}_p{p} {s['cond']} 0.37 {u}" for u in range(6)}
print("\n".join(sorted(out)))
PY
)
export D66_NUISANCE="$TEST_NUISANCE"
slot "${tests[@]}"
echo "$(date -Iseconds) finished tests"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d79/run:/d79:ro -v /mnt/newssd/cjkim/td/d80/run:/d80:ro \
    -v /mnt/newssd/cjkim/td/d81/run:/d81:ro -v "$D82:/d82:ro" -w /run/scripts \
    simdist:latest python d83_report.py /run /d79 /d80 /d81 /d82 /run/report > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
