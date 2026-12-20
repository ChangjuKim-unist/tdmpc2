#!/usr/bin/env bash
# Design 98 driver (/mnt/newssd/cjkim/td/d98/run): the design-96 recipe at true cap 0.30, gate first.
# Phase 1 (one pool): true-size reference U(0.28, 0.32) (PPO seeds 1-3) and NN nuisance + N0 clean fresh sessions (design-97 walks).
# Gate V: the reference ensemble at cap 0.30 on fresh evaluation seeds (offset OFF); fail -> stop (the rung is not walkable).
# Then identification (d97_identify.py, floor 0.28), ranges (students of designs 95/96 reused, others retrained) and tests of the
# session ensembles, the broad policy U(0.28, 1.00) of design 96 and the fixed range U(0.28, 0.38). Usage: D53_ITERS=1000 d98_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
: "${D53_ITERS:?}"
export D53_ITERS D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
CAP=0.30 S="71 72 73 74 75 76" OFF=40000 NN=4 N0=3 BN=12400 B0=12600 NI=6 TI=5 NO=6 TO=10
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt
echo "cap $CAP base_n $BN base_0 $B0 sessions n $NN 0 $N0 ident $NI x $TI s offset $NO x $TO s floor 0.28 eval_offset $OFF rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS" > params.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d98_* scripts/d97_* scripts/d96_* scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d41_*.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d54_slot.sh scripts/d45_expert.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
ens() { for u in 0 1 2 3 4 5; do echo "scripts/d84_job.sh D84_MEMBERS=$1 D66_NUISANCE=$NUI $2 $3 $CAP $u $OFF"; done; }  # MEMBERS NAME COND
rep() { docker run --rm -e D96_CAPS=$CAP -e "D96_TITLE=$1" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run /run/report $OFF; }
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d98 starting"
printf '0.30 d98_t030\n' > refs.txt
echo "0.28 1.00 d96_broad" > broad.txt
for s in 1 2 3 4; do for u in $S; do [[ -d checkpoints/students/d96_broad_p${s}_$u ]] || cp -r "$td/d96/run/checkpoints/students/d96_broad_p${s}_$u" checkpoints/students/; done; done
r=(); l=()
for s in 1 2 3; do r+=("scripts/d93_slotjob.sh none $s 0.28 0.32 d98_t030_p$s $S"); done
for c in n 0; do b=$BN; [[ $c == n ]] || b=$B0
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do
        for j in $(seq 1 $NI); do l+=("scripts/d94_log_job.sh cap30_${c}_$((b + 10 * k + j)) $CAP $((b + 10 * k + j)) $c $TI"); done
        for j in $(seq 1 $NO); do l+=("scripts/d94_log_job.sh cap48_${c}_$((b + 100 + 10 * k + j)) 0.48 $((b + 100 + 10 * k + j)) $c $TO"); done
    done; done
printf '%s\n' "${l[@]}" > logs.txt; printf '%s\n' "${r[@]}" > retrain.txt
slot "${r[@]}" "${l[@]}"
[[ $(ls logs/*/finished.txt | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
for s in 1 2 3; do check d98_t030_p$s $s 028_032 || exit 1; done
echo "$(date -Iseconds) finished logs and reference"
mapfile -t t < <(for c in n 0; do ens d98_t030_p1,d98_t030_p2,d98_t030_p3 d98_t030_ens3 $c; done)
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
docker run --rm -i -v "$root:/run" -w /run/scripts simdist:latest python - > gate.txt 2>&1 <<'PY'
import sys
sys.path.insert(0, ".")
import d79_report as R
f = {c: R.falls(R.rows_of(__import__("pathlib").Path("/run"), "0.30", "d98_t030_ens3", f"{c}_s40000")) for c in "n0"}
ok = f["n"] <= 25 and f["0"] <= 5
print(f"참 크기 앙상블 U(0.28, 0.32), 실제 상한 0.30: 낙상 교란 {f['n']} (한도 25), 교란 없음 {f['0']} (한도 5) -> V {'만족' if ok else '불만족'}")
print("GATE_PASS" if ok else "GATE_FAIL")
PY
if ! grep -q GATE_PASS gate.txt; then
    echo "$(date -Iseconds) gate V failed or errored; the broad policy and the fixed range are still tested (reported)"
    cp -r "$td/d95/run/checkpoints/students/"d95_k028_p?_7? checkpoints/students/ 2>/dev/null
    mapfile -t t2 < <(for c in n 0; do ens d96_broad_p1,d96_broad_p2,d96_broad_p3,d96_broad_p4 d96_broad_ens $c; ens d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4 d95_k028_ens $c; done)
    printf '%s\n' "${t2[@]}" >> tests.txt; slot "${t2[@]}"
    cp gate.txt report.txt; date -Iseconds > finished.txt; exit 0
fi
echo "$(date -Iseconds) gate V passed"
docker run --rm -v "$root:/run" -v $td/d74/run/logs:/c74:ro -v $td/d75/run/logs:/c75:ro -w /run simdist:latest \
    python scripts/d90_extract.py /c74 /c75 /run/scores.npz "/run/logs:cap*" > extract.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d97_identify.py scores.npz identification_$CAP.json $CAP $BN $B0 $NN $N0 $NI $TI $NO $TO > identification.txt 2>&1 || exit 1
echo "$(date -Iseconds) finished identification"
python3 - "$td" > ranges.txt <<'PY' || exit 1
import glob, json, os, sys
los = sorted({s["lo"] for s in json.load(open("identification_0.30.json")).values() if "lo" in s} | {0.28})
for lo in los:
    k = f"k{round(lo * 100):03d}"
    have = [d for d in (95, 96, 97) if os.path.isfile(f"{sys.argv[1]}/d{d}/run/checkpoints/students/d{d}_{k}_p4_76/params.pkl")]
    print(f"{lo:.2f} {lo + 0.10:.2f} d{have[0] if have else 98}_{k}")
PY
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d98 ]]; then for u in $S; do [[ -d checkpoints/students/${p}_p${s}_$u ]] || cp -r "$td/$d/run/checkpoints/students/${p}_p${s}_$u" checkpoints/students/; done
    else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
if ((${#j[@]})); then printf '%s\n' "${j[@]}" >> retrain.txt; slot "${j[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d98_* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
m4() { echo "$1_p1,$1_p2,$1_p3,$1_p4"; }
mapfile -t need < <(python3 - <<'PY'
import json
pre = {float(l.split()[0]): l.split()[2] for l in open("ranges.txt")}
need = {(pre[s["lo"]], s["cond"]) for s in json.load(open("identification_0.30.json")).values() if "lo" in s}
need |= {(pre[0.28], c) for c in "n0"} | {("d96_broad", c) for c in "n0"}
print("\n".join(f"{p} {c}" for p, c in sorted(need)))
PY
)
mapfile -t t2 < <(for x in "${need[@]}"; do set -- $x; ens "$(m4 $1)" $1_ens $2; done)
printf '%s\n' "${t2[@]}" >> tests.txt
slot "${t2[@]}"
echo "$(date -Iseconds) finished tests"
rep "상한 0.30 (설계 98)" > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
