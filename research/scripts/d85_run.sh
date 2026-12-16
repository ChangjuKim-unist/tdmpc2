#!/usr/bin/env bash
# Design 85 driver (in /mnt/newssd/cjkim/td/d85/run; scripts = design-84 run scripts + design-80 identification scripts + d85_*):
# end-to-end IRG at a new fault size, true cap 0.43. (1) 36 fresh logs: 3 sessions x 3 identification logs (cap 0.43) and 3 offset
# walks (known cap 0.48) per condition (n, 0). (2) Offset-corrected identification (d85_identify.py = d80_identify.py at 0.43).
# (3) For each distinct corrected size c: PPO seeds 1..NS of the skewed retraining U(c, c + 0.10) (d81_retrain_seed.sh), and the
# true-size reference U(0.41, 0.45) with PPO seeds 1, 2, 3. (4) At actual cap 0.43 in each session's condition: the seed
# ensemble of the range (d84e_eval.py, all NS members), every member alone, and the reference students alone (n and 0).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
NS=${D85_NS:?}
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
TEST_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "$D67_NDR" > ndr.txt; echo "test $TEST_NUISANCE" > nuisance.txt; echo "$NS" > ns.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d85_* scripts/d84_* scripts/d84e_* scripts/d81_* scripts/d80_identify.py scripts/d79_* scripts/d78_identify.py \
    scripts/d77_identify.py scripts/d75_identify.py scripts/d72_identify.py scripts/d71_* scripts/d67_retrain.sh scripts/d67_stage.sh \
    scripts/d67_job.sh scripts/d45_expert.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
echo "$(date -Iseconds) design 85 starting (NS $NS)"
mkdir -p logs
jobs=()
for c in n 0; do
    b=$([[ $c == n ]] && echo 9000 || echo 9100)
    for k in 1 2 3; do for j in 1 2 3; do
        jobs+=("scripts/d71_ident_job.sh cap43_${c}_$((b + 10 * k + j)) 0.43 $((b + 10 * k + j)) ALL:1.0 $c")
        jobs+=("scripts/d71_ident_job.sh cap48_${c}_$((b + 40 + 10 * k + j)) 0.48 $((b + 40 + 10 * k + j)) ALL:1.0 $c")
    done; done
done
slot "${jobs[@]}"
echo "$(date -Iseconds) finished collections"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d74/run/logs:/c74:ro -v /mnt/newssd/cjkim/td/d75/run/logs:/c75:ro \
    -w /run simdist:latest python scripts/d85_identify.py /c74 /c75 /run/logs /run/identification.json /run/ranges.txt \
    > identification.txt 2>&1 || exit 1
echo "$(date -Iseconds) finished identification"
S="71 72 73 74 75 76"
jobs=()
while read -r lo hi p; do
    for s in $(seq 1 "$NS"); do jobs+=("scripts/d81_retrain_seed.sh $s $lo $hi ${p}_p$s $S"); done
done < ranges.txt
for s in 1 2 3; do jobs+=("scripts/d81_retrain_seed.sh $s 0.41 0.45 d85_t_p$s $S"); done
printf '%s\n' "${jobs[@]}" > retrain.txt
slot "${jobs[@]}"
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do
    l=$(python3 -c "print(f'{round($lo * 100):03d}_{round($hi * 100):03d}')")
    for s in $(seq 1 "$NS"); do
        grep -q "D81 PPO seed $s" ${p}_p${s}_$l/dr/train.*.log || { echo "PPO seed check failed for $p seed $s"; exit 1; }
        for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || exit 1; done
    done
done < ranges.txt
for s in 1 2 3; do for u in $S; do test -s "checkpoints/students/d85_t_p${s}_$u/params.pkl" || exit 1; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t tests < <(NS=$NS TN="$TEST_NUISANCE" python3 - <<'PY'
import json, os
ns, tn = int(os.environ["NS"]), os.environ["TN"]
r = json.load(open("identification.json"))
out = set()
for s in r.values():
    if "prefix" not in s:
        continue
    p, c = s["prefix"], s["cond"]
    members = ",".join(f"{p}_p{k}" for k in range(1, ns + 1))
    for u in range(6):
        out.add(f"scripts/d84_job.sh D84_MEMBERS={members} D66_NUISANCE={tn} {p}_ens {c} 0.43 {u} 0")
        out |= {f"scripts/d79_ev_job.sh {p}_p{k} {c} 0.43 {u}" for k in range(1, ns + 1)}
for c in "n0":
    out |= {f"scripts/d79_ev_job.sh d85_t_p{k} {c} 0.43 {u}" for k in (1, 2, 3) for u in range(6)}
print("\n".join(sorted(out)))
PY
)
printf '%s\n' "${tests[@]}" > tests.txt
export D66_NUISANCE="$TEST_NUISANCE"
slot "${tests[@]}"
echo "$(date -Iseconds) finished tests"
docker run --rm -v "$root:/run" -w /run/scripts simdist:latest python d85_report.py /run "$NS" /run/report > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
