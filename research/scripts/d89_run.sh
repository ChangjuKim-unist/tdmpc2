#!/usr/bin/env bash
# Design 89 driver (d88_run.sh with the reference P = true-size seed ensemble PREFIX_t_ens3, tested and gated first; range
# members alone are tested in nuisance sessions only (K1), single reference students last as a secondary measure) (in /mnt/newssd/cjkim/td/<root>; scripts = design-85 run scripts + d86_*): d85_run.sh with the true cap and
# seed bases as parameters. End-to-end IRG at true cap TRUE: (1) 36 fresh logs, 3 sessions x 3 identification logs (cap TRUE) and
# 3 offset walks (known cap 0.48) per condition (n, 0); (2) offset-corrected identification (d86_identify.py); (3) for each distinct
# corrected size c, PPO seeds 1..NS of the skewed retraining U(c, c + 0.10), and the true-size reference U(TRUE - 0.02, TRUE + 0.02)
# with PPO seeds 1, 2, 3; (4) at actual cap TRUE in each session's condition: the seed ensemble of the range (all NS members) and
# every member alone. The reference (retrained alongside the collections) is tested first; when the feasibility gate V fails the
# driver stops after identification (no range retraining).
# Usage: D86_TRUE=0.31 D86_BASE_N=9200 D86_BASE_0=9300 D86_PREFIX=d86 D85_NS=4 d86_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
NS=${D85_NS:?}
export D86_TRUE=${D86_TRUE:?} D86_BASE_N=${D86_BASE_N:?} D86_BASE_0=${D86_BASE_0:?} D86_PREFIX=${D86_PREFIX:?}
TRUE=$(python3 -c "print(f'{$D86_TRUE:.2f}')")
TAG=$(python3 -c "print(f'cap{round($D86_TRUE * 100):02d}')")
RLO=$(python3 -c "print(f'{$D86_TRUE - 0.02:.2f}')"); RHI=$(python3 -c "print(f'{$D86_TRUE + 0.02:.2f}')")
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
TEST_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "$D67_NDR" > ndr.txt; echo "test $TEST_NUISANCE" > nuisance.txt; echo "$NS" > ns.txt
echo "true $TRUE base_n $D86_BASE_N base_0 $D86_BASE_0 prefix $D86_PREFIX reference U($RLO, $RHI)" > params.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d89_* scripts/d88_* scripts/d87_* scripts/d86_* scripts/d85_* scripts/d84_* scripts/d84e_* scripts/d81_* scripts/d80_identify.py scripts/d79_* \
    scripts/d78_identify.py scripts/d77_identify.py scripts/d75_identify.py scripts/d72_identify.py scripts/d71_* scripts/d67_retrain.sh \
    scripts/d67_stage.sh scripts/d67_job.sh scripts/d45_expert.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
echo "$(date -Iseconds) design 89 starting (true $TRUE, NS $NS)"
mkdir -p logs
S="71 72 73 74 75 76"
# phase 1: true-size reference retraining (3 jobs) and the 36 collections share the four GPU slots
jobs=()
for s in 1 2 3; do jobs+=("scripts/d81_retrain_seed.sh $s $RLO $RHI ${D86_PREFIX}_t_p$s $S"); done
for c in n 0; do
    b=$([[ $c == n ]] && echo "$D86_BASE_N" || echo "$D86_BASE_0")
    for k in 1 2 3; do for j in 1 2 3; do
        jobs+=("scripts/d71_ident_job.sh ${TAG}_${c}_$((b + 10 * k + j)) $TRUE $((b + 10 * k + j)) ALL:1.0 $c")
        jobs+=("scripts/d71_ident_job.sh cap48_${c}_$((b + 40 + 10 * k + j)) 0.48 $((b + 40 + 10 * k + j)) ALL:1.0 $c")
    done; done
done
printf '%s\n' "${jobs[@]}" > phase1.txt
slot "${jobs[@]}"
echo "$(date -Iseconds) finished reference retraining and collections"
for s in 1 2 3; do
    grep -q "D81 PPO seed $s" ${D86_PREFIX}_t_p${s}_$(python3 -c "print(f'{round($RLO * 100):03d}_{round($RHI * 100):03d}')")/dr/train.*.log \
        || { echo "PPO seed check failed for reference seed $s"; exit 1; }
    for u in $S; do test -s "checkpoints/students/${D86_PREFIX}_t_p${s}_$u/params.pkl" || exit 1; done
done
# phase 2: the true-size reference seed ensemble at the true cap, then the feasibility gate V
REFM="${D86_PREFIX}_t_p1,${D86_PREFIX}_t_p2,${D86_PREFIX}_t_p3"
mapfile -t refs < <(for c in n 0; do for u in 0 1 2 3 4 5; do
    echo "scripts/d84_job.sh D84_MEMBERS=$REFM D66_NUISANCE=$TEST_NUISANCE ${D86_PREFIX}_t_ens3 $c $TRUE $u 0"; done; done)
export D66_NUISANCE="$TEST_NUISANCE"
slot "${refs[@]}"
echo "$(date -Iseconds) finished reference ensemble tests"
docker run --rm -e D86_TRUE -e D86_BASE_N -e D86_BASE_0 -e D86_PREFIX -v "$root:/run" \
    -v /mnt/newssd/cjkim/td/d74/run/logs:/c74:ro -v /mnt/newssd/cjkim/td/d75/run/logs:/c75:ro \
    -w /run simdist:latest python scripts/d86_identify.py /c74 /c75 /run/logs /run/identification.json /run/ranges.txt \
    > identification.txt 2>&1 || exit 1
echo "$(date -Iseconds) finished identification"
docker run --rm -v "$root:/run" -w /run/scripts simdist:latest python d89_report.py /run "$NS" "$TRUE" "$D86_PREFIX" /run/report gate \
    > gate.txt 2>&1
if ! grep -q GATE_PASS gate.txt; then
    echo "$(date -Iseconds) gate V failed or errored; stopping after the reference (see gate.txt)"
    cp gate.txt report.txt
    date -Iseconds > finished.txt
    exit 0
fi
echo "$(date -Iseconds) gate V passed"
jobs=()
while read -r lo hi p; do
    for s in $(seq 1 "$NS"); do jobs+=("scripts/d81_retrain_seed.sh $s $lo $hi ${p}_p$s $S"); done
done < ranges.txt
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
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t tests < <(NS=$NS TN="$TEST_NUISANCE" CAP=$TRUE PFX=$D86_PREFIX python3 - <<'PY'
import json, os
ns, tn, cap, pfx = int(os.environ["NS"]), os.environ["TN"], os.environ["CAP"], os.environ["PFX"]
r = json.load(open("identification.json"))
ens, mem = set(), set()
for s in r.values():
    if "prefix" not in s:
        continue
    p, c = s["prefix"], s["cond"]
    members = ",".join(f"{p}_p{k}" for k in range(1, ns + 1))
    for u in range(6):
        ens.add(f"scripts/d84_job.sh D84_MEMBERS={members} D66_NUISANCE={tn} {p}_ens {c} {cap} {u} 0")
        if c == "n":
            mem |= {f"scripts/d79_ev_job.sh {p}_p{k} {c} {cap} {u}" for k in range(1, ns + 1)}
ref = {f"scripts/d79_ev_job.sh {pfx}_t_p{k} {c} {cap} {u}" for c in "n0" for k in (1, 2, 3) for u in range(6)}
print("\n".join(sorted(ens) + sorted(mem) + sorted(ref)))
PY
)
printf '%s\n' "${tests[@]}" > tests.txt
export D66_NUISANCE="$TEST_NUISANCE"
slot "${tests[@]}"
echo "$(date -Iseconds) finished tests"
docker run --rm -v "$root:/run" -w /run/scripts simdist:latest python d89_report.py /run "$NS" "$TRUE" "$D86_PREFIX" /run/report \
    > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
