#!/usr/bin/env bash
# Design 99 driver (gpu1 /mnt/newssd/cjkim/td/d99/run): identification walks by the fixed-range student ensemble
# U(0.28, 0.38) (d95_k028, 4 seeds) instead of the MPPI planner.
# Stage A (development): 16 student-walked logs of 10 s per speed at caps 0.33, 0.36, 0.43, 0.48 and conditions n, 0 (seeds
# 20001-20716); d99_dev.py picks the log plan by the registered rule (or NONE -> stop).
# Stage B (confirmation): the design-97 end-to-end at true caps 0.33, 0.36, 0.43 on 21 fresh sessions (seeds 21011-22136) and
# fresh evaluation seeds (offset 50000), with the chosen plan; everything else as design 97. Jobs run through d54_slot_t.sh
# (free GPU only, time limits, one retry). Usage: D53_ITERS=1000 d99_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
: "${D53_ITERS:?}"
export D53_ITERS D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
CAPS="0.33 0.36 0.43" S="71 72 73 74 75 76" OFF=50000 NN=4 N0=3 NI=6 NO=6 TO=10
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
declare -A DEVB=([0.33]=20000 [0.36]=20200 [0.43]=20400 [0.48]=20600)  # stage A: n BASE + j, 0 BASE + 100 + j, j = 1..16
declare -A BASE=([0.33]=21000 [0.36]=21400 [0.43]=21800)  # stage B as design 97: n BASE (offset logs +100), 0 BASE + 200 (+300)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt; echo "$WALKER" > walker.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d99_* scripts/d54_slot_t.sh scripts/d97_* scripts/d96_* scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d36_collect.py scripts/d66_* scripts/d54_validate.py scripts/d53_legpatch.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }  # DESIGN PREFIX
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d99 starting"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
# ---- stage A ----
if [[ ! -s dev.txt ]]; then
    l=()
    for cap in 0.33 0.36 0.43 0.48; do for c in n 0; do
        b=${DEVB[$cap]}; [[ $c == n ]] || b=$((b + 100))
        for j in $(seq 1 16); do l+=("scripts/d99_log_job.sh pcap${cap#0.}_${c}_$((b + j)) $cap $((b + j)) $c 10 $WALKER"); done
    done; done
    printf '%s\n' "${l[@]}" > logs_dev.txt
    slot "${l[@]}"
    [[ $(ls logs/pcap*_20???/finished.txt | wc -l) == ${#l[@]} ]] || { echo "missing development logs"; exit 1; }
    echo "$(date -Iseconds) finished development logs"
    docker run --rm -v "$root:/run" -v $td/d74/run/logs:/c74:ro -v $td/d75/run/logs:/c75:ro -w /run simdist:latest \
        python scripts/d90_extract.py /c74 /c75 /run/scores_dev.npz "/run/logs:pcap*_20???" > extract_dev.log 2>&1 || exit 1
    docker run --rm -v "$root:/run" -v $td/d97/run/scores.npz:/d97.npz:ro -w /run simdist:latest \
        python scripts/d99_dev.py scores_dev.npz /d97.npz 2000 > dev.tmp 2>&1 && mv dev.tmp dev.txt || exit 1
fi
python3 - "$td" > saturation.txt <<'PY' || true
import glob, json, sys
mean = lambda x: sum(x) / len(x)
print("|상한 · 조건|policy 로그 상한 도달 비율 (단계 A)|planner 로그 (설계 97)|")
print("|---|---:|---:|")
for cap in ("33", "36", "43", "48"):
    for c in "n0":
        f = lambda pat: [json.load(open(x))["cap_active_joint_fraction"] for x in glob.glob(pat)]
        a, b = f(f"logs/pcap{cap}_{c}_20???/s0?/summary.json"), f(f"{sys.argv[1]}/d97/run/logs/cap{cap}_{c}_*/s0?/summary.json")
        pa = f"{100 * mean(a):.1f}%" if a else "-"
        pb = f"{100 * mean(b):.1f}%" if b else "-"
        print(f"|0.{cap} · {c}|{pa} ({len(a)})|{pb} ({len(b)})|")
PY
sel=$(grep '^SELECTED' dev.txt)
echo "$(date -Iseconds) stage A: $sel"
if [[ $sel == "SELECTED NONE" ]]; then cp dev.txt report.txt; date -Iseconds > finished.txt; exit 0; fi
TI=$(sed -E 's/.*ident 6x([0-9]+)s.*/\1/' <<< "$sel"); OP=$(sed -E 's/.*offset (P48|P36|M48) .*/\1/' <<< "$sel")
case $OP in P48) KNOWN=0.48 OPRE=pcap;; P36) KNOWN=0.36 OPRE=pcap;; M48) KNOWN=0.48 OPRE=cap;; *) echo "bad selection"; exit 1;; esac
echo "caps $CAPS bases 21000 21400 21800 sessions n $NN 0 $N0 ident $NI x $TI s (student) offset $NO x $TO s $OP known $KNOWN floor 0.28 eval_offset $OFF rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS" > params.txt
# ---- stage B ----
for s in 1 2 3; do cpst d95 d95_t_p$s; cpst d96 d96_t036_p$s; cpst d96 d96_t043_p$s; done
for s in 1 2 3 4; do cpst d96 d96_broad_p$s; done
printf '0.33 d95_t\n0.36 d96_t036\n0.43 d96_t043\n' > refs.txt
echo "0.28 1.00 d96_broad" > broad.txt
l=()
for cap in $CAPS; do for c in n 0; do
    b=${BASE[$cap]}; [[ $c == n ]] || b=$((b + 200))
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do
        for j in $(seq 1 $NI); do l+=("scripts/d99_log_job.sh pcap${cap#0.}_${c}_$((b + 10 * k + j)) $cap $((b + 10 * k + j)) $c $TI $WALKER"); done
        for j in $(seq 1 $NO); do
            o=$((b + 100 + 10 * k + j))
            if [[ $OPRE == pcap ]]; then l+=("scripts/d99_log_job.sh pcap${KNOWN#0.}_${c}_$o $KNOWN $o $c $TO $WALKER")
            else l+=("scripts/d94_log_job.sh cap48_${c}_$o 0.48 $o $c $TO"); fi
        done
    done; done; done
printf '%s\n' "${l[@]}" > logs.txt
slot "${l[@]}"
[[ $(ls -d logs/*_2[12]???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs"
docker run --rm -v "$root:/run" -v $td/d74/run/logs:/c74:ro -v $td/d75/run/logs:/c75:ro -w /run simdist:latest \
    python scripts/d90_extract.py /c74 /c75 /run/scores.npz "/run/logs:*_21???,*_22???" > extract.log 2>&1 || exit 1
: > identification.txt
for cap in $CAPS; do
    docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d99_identify.py scores.npz identification_$cap.json $cap ${BASE[$cap]} $((BASE[$cap] + 200)) $NN $N0 $NI $TI $NO $TO $KNOWN pcap $OPRE >> identification.txt 2>&1 || exit 1
done
echo "$(date -Iseconds) finished identification"
python3 - "$td" > ranges.txt <<'PY' || exit 1
import glob, json, os, sys
los = sorted({s["lo"] for f in glob.glob("identification_*.json") for s in json.load(open(f)).values() if "lo" in s} | {0.28})
for lo in los:
    k = f"k{round(lo * 100):03d}"
    have = [d for d in (95, 96, 97) if os.path.isfile(f"{sys.argv[1]}/d{d}/run/checkpoints/students/d{d}_{k}_p4_76/params.pkl")]
    print(f"{lo:.2f} {lo + 0.10:.2f} d{have[0] if have else 99}_{k}")
PY
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d99 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d99_* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
for p in d95_t d96_t036 d96_t043; do for s in 1 2 3; do for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t t < <(NUI="$NUI" OFF=$OFF python3 - <<'PY'
import json, os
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
docker run --rm -e "D96_TITLE=식별 걷기를 고정 범위 학생으로 (설계 99)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run /run/report $OFF > report.txt 2>&1
docker run --rm -i -v "$root:/run" -w /run simdist:latest python - > safety.txt 2>&1 <<'PY'
import json
D97 = {"0.33": 29.2, "0.36": 31.8, "0.43": 25.0}  # design-97 walking falls per nuisance session (identification + offset logs)
ok = True
for cap, ref in D97.items():
    S = [s for s in json.load(open(f"identification_{cap}.json")).values() if s["cond"] == "n"]
    f = sum(s["falls_ident"] + s["falls_offset"] for s in S) / len(S)
    st = sum(s["settling"] for s in S) / len(S)
    ok &= f <= 0.25 * ref
    print(f"{cap} n: walking falls per session {f:.1f} (design 97 {ref}, limit {0.25 * ref:.2f}), settling falls {st:.1f}")
print(f"S {'met' if ok else 'not met'}")
PY
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
