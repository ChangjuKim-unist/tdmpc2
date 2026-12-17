#!/usr/bin/env bash
# Design 96 driver (/mnt/newssd/cjkim/td/d96/run): ONE frozen recipe at true caps 0.33, 0.36, 0.43 from fresh short logs.
# Phase 1 (one pool): NN nuisance + N0 clean sessions per cap x 3 identification logs (8 s per speed) and 3 offset logs (cap 0.48, 15 s);
# true-size references U(cap - 0.02, cap + 0.02) (PPO seeds 1-3; 0.33 reused from design 95) and the broad policy U(0.28, 1.00)
# (PPO seeds 1-4). Phase 2: identification (d94_identify.py), ranges without design-95 students retrained (PPO seeds 1-4).
# Phase 3: every ensemble tested anew on fresh evaluation seeds (offset OFF). Same D53_ITERS for everything.
# Usage: D53_ITERS=1000 d96_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td; old=$td/d95/run
: "${D53_ITERS:?}"
export D53_ITERS D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
CAPS="0.33 0.36 0.43" S="71 72 73 74 75 76" OFF=20000 NN=4 N0=3
declare -A BASE=([0.33]=11000 [0.36]=11400 [0.43]=11800)  # n: BASE (offset logs +100), 0: BASE + 200 (+300)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt
echo "caps $CAPS bases 11000 11400 11800 sessions n $NN 0 $N0 ident 8 s offset 15 s floor 0.28 eval_offset $OFF rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS" > params.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d96_* scripts/d95_* scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d41_*.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d54_slot.sh scripts/d45_expert.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d96 starting"
for s in 1 2 3; do for u in $S; do [[ -d checkpoints/students/d95_t_p${s}_$u ]] || cp -r "$old/checkpoints/students/d95_t_p${s}_$u" checkpoints/students/; done; done
printf '0.33 d95_t\n0.36 d96_t036\n0.43 d96_t043\n' > refs.txt
echo "0.28 1.00 d96_broad" > broad.txt
l=(); r=()
for cap in $CAPS; do for c in n 0; do
    b=${BASE[$cap]}; [[ $c == n ]] || b=$((b + 200))
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do for j in 1 2 3; do
        l+=("scripts/d94_log_job.sh cap${cap#0.}_${c}_$((b + 10 * k + j)) $cap $((b + 10 * k + j)) $c 8")
        l+=("scripts/d94_log_job.sh cap48_${c}_$((b + 100 + 10 * k + j)) 0.48 $((b + 100 + 10 * k + j)) $c 15"); done; done; done; done
for s in 1 2 3; do
    r+=("scripts/d93_slotjob.sh none $s 0.34 0.38 d96_t036_p$s $S" "scripts/d93_slotjob.sh none $s 0.41 0.45 d96_t043_p$s $S"); done
for s in 1 2 3 4; do r+=("scripts/d93_slotjob.sh none $s 0.28 1.00 d96_broad_p$s $S"); done
printf '%s\n' "${l[@]}" > logs.txt; printf '%s\n' "${r[@]}" > retrain.txt
slot "${r[@]}" "${l[@]}"  # the long jobs first, so that the short logs fill the gaps
[[ $(ls logs/*/finished.txt | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
for s in 1 2 3; do check d96_t036_p$s $s 034_038 || exit 1; check d96_t043_p$s $s 041_045 || exit 1; done
for s in 1 2 3 4; do check d96_broad_p$s $s 028_100 || exit 1; done
echo "$(date -Iseconds) finished logs, references and broad policy"
docker run --rm -v "$root:/run" -v $td/d74/run/logs:/c74:ro -v $td/d75/run/logs:/c75:ro -w /run simdist:latest \
    python scripts/d90_extract.py /c74 /c75 /run/scores.npz "/run/logs:cap*" > extract.log 2>&1 || exit 1
: > identification.txt
for cap in $CAPS; do
    docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d94_identify.py scores.npz identification_$cap.json $cap ${BASE[$cap]} $((BASE[$cap] + 200)) $NN $N0 >> identification.txt 2>&1 || exit 1
done
echo "$(date -Iseconds) finished identification"
python3 - "$old" > ranges.txt <<'PY' || exit 1
import glob, json, os, sys
los = sorted({s["lo"] for f in glob.glob("identification_*.json") for s in json.load(open(f)).values() if "lo" in s} | {0.28})
for lo in los:
    have = os.path.isdir(f"{sys.argv[1]}/checkpoints/students/d95_k{round(lo * 100):03d}_p4_76")
    print(f"{lo:.2f} {lo + 0.10:.2f} d{95 if have else 96}_k{round(lo * 100):03d}")
PY
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    if [[ $p == d95_* ]]; then for u in $S; do [[ -d checkpoints/students/${p}_p${s}_$u ]] || cp -r "$old/checkpoints/students/${p}_p${s}_$u" checkpoints/students/; done
    else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
if ((${#j[@]})); then printf '%s\n' "${j[@]}" >> retrain.txt; slot "${j[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d96_* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t t < <(NUI="$NUI" OFF=$OFF python3 - <<'PY'
import glob, json, os
pre = {float(l.split()[0]): l.split()[2] for l in open("ranges.txt")}
refs = dict(l.split() for l in open("refs.txt"))
need = set()
for cap, p in refs.items():
    ident = json.load(open(f"identification_{cap}.json"))
    for c in "n0":
        need |= {(cap, p + "_ens3", c, p, 3), (cap, "d96_broad_ens", c, "d96_broad", 4), (cap, pre[0.28] + "_ens", c, pre[0.28], 4)}
    need |= {(cap, pre[s["lo"]] + "_ens", s["cond"], pre[s["lo"]], 4) for s in ident.values() if "lo" in s}
for cap, name, c, p, n in sorted(need):
    for u in range(6):
        print(f"scripts/d84_job.sh D84_MEMBERS={','.join(f'{p}_p{k}' for k in range(1, n + 1))} D66_NUISANCE={os.environ['NUI']} {name} {c} {cap} {u} {os.environ['OFF']}")
PY
)
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
echo "$(date -Iseconds) finished tests"
docker run --rm -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run /run/report $OFF > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
