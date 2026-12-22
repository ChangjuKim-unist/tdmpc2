#!/usr/bin/env bash
# Design 108 driver (gpu1 /mnt/newssd/cjkim/td/d108/run): replication of designs 102, 103 and 104 with seed-varied identification logs.
# Same method, thresholds and criteria; the only change is design 37's start variation in every student-walked log (d107_log_job.sh),
# so that every seed is a distinct trial (designs 99-106 logs of the same walker unit were identical; d107_seed_audit.py).
# Walker: fixed-range student ensemble U(0.28, 0.38) (d95_k028, 4 seeds), 0.9/1.2 m/s, model F (design-101 calibration, read-only),
# class ACCEPT 0.998, MARGIN 1.05, "none" only at the end; plan ident 6 x 10 s, offset P36 6 x 10 s, read lb0.002, floor 0.28.
# Logs (fresh seeds 31001-33536):
#   A/H students: fault-free 24 per condition (31001-31024 n, 31101-31124 0), FL K_p 0 12 (31201- n, 31301- 0), RR K_p 0 12 (31401-, 31501-)
#   H planner (design-97 walk, 0.3/0.6 m/s, 5 s, as design 104): FL 31601- n, 31701- 0; RR 31801- n, 31901- 0 (12 each)
#   sessions: caps 0.30/0.33/0.36/0.43, n 4 + 0 3 each (BASE 32000/32400/32800/33200 as designs 102/103), eval offset 70000.
# Then: distinctness check (d107_seed_audit.py + d108_seedcheck.py), scoring, A (d108_stage_a.py), H1-H3 (d104_handover.py unchanged;
# H1 sessions = this design's 28 through an empty second run folder), identification, ranges (new prefix d108_), retraining if needed,
# tests, V/K2 (d96_report.py), S (d108_safety.py). Slot locks shared with design 107 (D54_LOCKDIR). Usage: D53_ITERS=1000 d108_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
CAL=$td/d101/run/calib
: "${D53_ITERS:?}"
export D53_ITERS D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
export SPEEDS="0.9 1.2"
CAPS="0.30 0.33 0.36 0.43" S="71 72 73 74 75 76" OFF=70000 NN=4 N0=3 NI=6 NO=6 TO=10
CLASS="0.998 1.05 1000000000" TI=10 OP=P36 KNOWN=0.36 READ=lb0.002
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
declare -A BASE=([0.30]=32000 [0.33]=32400 [0.36]=32800 [0.43]=33200)  # n BASE (offset logs +100), 0 BASE + 200 (+300)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt; echo "$WALKER speeds $SPEEDS calibration $CAL vary" > walker.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d108_* scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d104_handover.py scripts/d104_planner_log_job.sh scripts/d103_* scripts/d102_* scripts/d101_* scripts/d100_* scripts/d99_* scripts/d54_slot_t.sh scripts/d97_* scripts/d96_* scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d36_collect.py scripts/d66_* scripts/d54_validate.py scripts/d53_legpatch.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }  # DESIGN PREFIX
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d108 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; cpst d96 d96_broad_p$s; done
for s in 1 2 3; do cpst d95 d95_t_p$s; cpst d96 d96_t036_p$s; cpst d96 d96_t043_p$s; cpst d103 d98_t030_p$s; done
echo "caps $CAPS bases 32000 32400 32800 33200 sessions n $NN 0 $N0 ident $NI x $TI s (student, speeds $SPEEDS, start variation) offset $NO x $TO s $OP known $KNOWN model F read $READ class $CLASS floor 0.28 eval_offset $OFF rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS free 31001-31124 legs 31201-31512 planner 31601-31912" > params.txt
printf '0.30 d98_t030\n0.33 d95_t\n0.36 d96_t036\n0.43 d96_t043\n' > refs.txt
echo "0.28 1.00 d96_broad" > broad.txt
# ---- logs ----
l=()
for x in "none 31000 24 ALL:1.0" "legFL0 31200 12 FL:0" "legRR0 31400 12 RR:0"; do read -r g b k leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 $k); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
for x in "FL 31600" "RR 31800"; do read -r leg b <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 12); do l+=("scripts/d104_planner_log_job.sh p${leg}0_${c}_$((bb + j)) 1.0 $((bb + j)) $c 5 $leg:0"); done
    done
done
for cap in $CAPS; do for c in n 0; do
    b=${BASE[$cap]}; [[ $c == n ]] || b=$((b + 200))
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do
        for j in $(seq 1 $NI); do l+=("scripts/d107_log_job.sh pcap${cap#0.}_${c}_$((b + 10 * k + j)) $cap $((b + 10 * k + j)) $c $TI $WALKER"); done
        for j in $(seq 1 $NO); do o=$((b + 100 + 10 * k + j)); l+=("scripts/d107_log_job.sh pcap${KNOWN#0.}_${c}_$o $KNOWN $o $c $TO $WALKER"); done
    done; done; done
printf '%s\n' "${l[@]}" > logs.txt
slot "${l[@]}"
[[ $(ls logs/*_3????/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
grep -q "D107 start variation installed (seed 31201)" logs/legFL0_n_31201/s03/run.log || { echo "start variation check failed"; exit 1; }
docker run --rm -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit.txt 2>&1 || { echo "seed audit failed"; exit 1; }
python3 scripts/d108_seedcheck.py < seed_audit.txt > seedcheck.txt || { echo "seed check failed: $(tail -1 seedcheck.txt)"; exit 1; }
echo "$(date -Iseconds) $(tail -1 seedcheck.txt)"
# ---- scoring ----
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
    python scripts/d90_extract.py /calib /calib /run/scores_free.npz "/run/logs:none_*_31???,legFL0_*_31???,legRR0_*_31???" > extract_free.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
    python scripts/d90_extract.py /calib /calib /run/scores.npz "/run/logs:pcap*_3????" > extract.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v $td/d74/run/logs:/c74:ro -v $td/d75/run/logs:/c75:ro -w /run simdist:latest \
    python scripts/d90_extract.py /c74 /c75 /run/scores_planner.npz "/run/logs:pFL0_*,pRR0_*" > extract_planner.log 2>&1 || exit 1
echo "$(date -Iseconds) finished scoring"
# ---- A (design-102 stage-A limits at the fixed setting) ----
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d108_stage_a.py scores_free.npz 2000 > stage_a.tmp 2>&1 && mv stage_a.tmp stage_a.txt || exit 1
echo "$(date -Iseconds) $(grep '^A ' stage_a.txt)"
# ---- identification (designs 102/103) ----
: > identification.txt
for cap in $CAPS; do
    docker run --rm -e "D102_CLASS=$CLASS" -v "$root:/run" -w /run simdist:latest python scripts/d102_identify.py scores.npz identification_$cap.json $cap ${BASE[$cap]} $((BASE[$cap] + 200)) $NN $N0 $NI $TI $NO $TO $KNOWN pcap pcap $READ >> identification.txt 2>&1 || exit 1
done
echo "$(date -Iseconds) finished identification"
# ---- H1-H3 (design 104, unchanged script; H1 over this design's 28 sessions only) ----
mkdir -p h1_empty && ln -sfn ../scores.npz h1_empty/scores.npz
docker run --rm -e "D104_PREFIX=sFL0=legFL0,sRR0=legRR0" -v "$root:/run" -w /run simdist:latest \
    python scripts/d104_handover.py scores_free.npz scores_planner.npz scores_free.npz /run /run/h1_empty 2000 > handover.tmp 2>&1 \
    && mv handover.tmp handover.txt || exit 1
echo "$(date -Iseconds) handover $(grep '^VERDICT' handover.txt)"
# ---- ranges, retraining, tests (designs 102/103) ----
python3 scripts/d100_ranges.py "$td" 108 > ranges.txt || exit 1
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d108 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d108_* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
for p in d95_t d96_t036 d96_t043 d98_t030; do for s in 1 2 3; do for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t t < <(NUI="$NUI" OFF=$OFF python3 scripts/d100_tests.py)
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
n=$(ls -d eval/*/*/*_s$OFF/finished.txt 2>/dev/null | wc -l)
((n == ${#t[@]})) || { echo "missing tests ($n of ${#t[@]})"; exit 1; }
echo "$(date -Iseconds) finished tests"
docker run --rm -e "D96_CAPS=$CAPS" -e "D96_TITLE=시드가 다른 로그로 설계 102·103 다시 하기 (설계 108)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run /run/report $OFF > report.txt 2>&1
python3 scripts/d108_safety.py > safety.txt 2>&1
{
    grep '^A ' stage_a.txt
    grep -o 'V [^,]*, K2 [^)]*' report.txt | head -1
    tail -1 safety.txt
    grep '^H1 ' handover.txt | tail -1
    grep '^VERDICT' handover.txt
} > verdict.txt
echo "$(date -Iseconds) finished report: $(tr '\n' ' ' < verdict.txt)"
date -Iseconds > finished.txt
