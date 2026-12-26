#!/usr/bin/env bash
# Design 134 driver, stage I (gpu1 /mnt/newssd/cjkim/td/d134/run): integration of the leg line (design 133: model L, rule D
# T 50 a 0.85 m 1.02, hand-over to the design-120 teacher) and the cap line (design 132: per-log vote 3, confirmation walk at 0.9 m/s,
# size from both sets floor 0.28, routing d127_route.py with G = d128_g); one session = leg decision on the first set, then the cap
# line (d134_integrate.py). Harness per true fault: re-stand (D129_RESTAND) for leg K_p 0 sessions, plain reset for the others.
#   I-1 cross-application on logs the other line never saw: the leg decision on the design-132 logs (plain reset: fault-free 24 per
#       condition, cap logs, the 28 cap sessions' first sets) and the cap line on the design-133 logs (re-stand: legs FR FL RR RL, 12 per
#       leg and condition).
#   I-2 fresh true all-joint K_p fault sessions (ALL K_p 0.35 and 0.75, cap 1.0, plain reset, the design-132 session layout: n 4 + 0 3
#       sessions per K_p; first set pall{K}_{c}_{b+10k+j}, second set b+50+10k+j at 0.9 m/s only, offset logs pall{K}o36 at the known
#       cap 0.36 with the same ALL fault), routed policy against the nominal policy under the same ALL fault (K2A, d134_k2a.py).
#   I-3 registered stand check: policy standing at command 0 (SPEEDS 0 0) at cap 0.30 n / 0 and cap 1.0 n, plain reset: falls in the
#       zero-action holds after resets against falls while the policy stands (d134_stand.py).
# Fresh seeds: ALL sessions 28011-28346 (K_p 0.35) and 28411-28746 (K_p 0.75); stand check 28901-28915; eval offset 77000.
# Verdict of stage I: C, L3, K2F-I, A, K2A (d134 document). Usage: d134_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
D14=$td/d114/run; D32=$td/d132/run; D33=$td/d133/run; CAL=$td/d101/run/calib
export D53_ITERS=1000 D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
export SPEEDS="0.9 1.2"
S="71 72 73 74 75 76" OFF=77000 NN=4 N0=3 NI=6 NO=6 TI=10 TO=10 KNOWN=0.36 READ=lb0.002
export D127_G=d128_g D100_REUSE="95 96 97 128 130 132" VOTE=3
CLASS="0.997 1.05 1000000000" LEGSET="50 0.85 1.02"
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
MF=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4; ML=d122_t030_p4,d122_t030_p5,d122_t030_p6,d122_t030_p7
MN=d119_k099_p1,d119_k099_p2,d119_k099_p3,d119_k099_p4
declare -A BASE=([35]=28000 [75]=28400)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d134_* scripts/d133_* scripts/d132_* scripts/d130_* scripts/d129_* scripts/d128_* scripts/d127_* scripts/d119_* scripts/d117_* scripts/d116_* scripts/d114_* scripts/d112_* scripts/d110_handover.py scripts/d108_* scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d102_* scripts/d100_* scripts/d96_report.py scripts/d93_* scripts/d90_lib.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d71_* scripts/d66_* scripts/d54_slot_t.sh scripts/d53_legpatch.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG [ITERS]
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + ${4:-$D53_ITERS})).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
seedcheck() {  # TAG
    docker run --rm -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit_$1.txt 2>&1 || { echo "seed audit failed"; return 1; }
    python3 scripts/d108_seedcheck.py < seed_audit_$1.txt > seedcheck_$1.txt || { echo "seed check failed: $(tail -1 seedcheck_$1.txt)"; return 1; }
    echo "$(date -Iseconds) $1 $(tail -1 seedcheck_$1.txt)"; }
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d134 stage I starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; cpst d96 d96_broad_p$s; cpst d119 d119_k099_p$s; done
for s in 4 5 6 7; do cpst d122 d122_t030_p$s; done
for s in 1 2 3 4; do for u in $S; do for p in d119_k099 d95_k028; do test -s checkpoints/students/${p}_p${s}_$u/params.pkl || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
for s in 4 5 6 7; do for u in $S; do test -s checkpoints/students/d122_t030_p${s}_$u/params.pkl || { echo "missing student d122_t030_p${s}_$u"; exit 1; }; done; done
python3 scripts/d128_threshold.py "$td/d117/run" 85000 > threshold.txt || { echo "threshold failed"; exit 1; }
RP=$(awk '/^THRESHOLD/ {print $2}' threshold.txt); [[ $RP == 0.721348 ]] || { echo "threshold changed: $RP"; exit 1; }
for f in "$D32/verdict.txt" "$D33/finished.txt" "$D33/scores_test.npz" "$D32/scores_free.npz" "$D32/scores.npz"; do test -s "$f" || { echo "missing $f"; exit 1; }; done
echo "stage I: leg decision model L $LEGSET (design 133 calibration: $CAL + $D33/logs/lcal*), cap line as design 132 (vote $VOTE, class $CLASS, confirmation at 0.9 m/s, size from both sets floor 0.28, routing d127_route G = d128_g, threshold $RP); cross-application on $D32 (plain) and $D33 (re-stand) logs; ALL K_p 0.35 / 0.75 sessions (bases 28000 / 28400, n $NN 0 $N0, ident $NI x $TI s, offset $NO x $TO s at $KNOWN with the ALL fault), eval offset $OFF, nominal d119_k099; stand check 28901-28915 (SPEEDS 0 0)" > params.txt
# ---- I-2 and I-3 logs ----
l=()
for K in 35 75; do for c in n 0; do
    b=${BASE[$K]}; [[ $c == n ]] || b=$((b + 200))
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do
        for j in $(seq 1 $NI); do l+=("scripts/d107_log_job.sh pall${K}_${c}_$((b + 10 * k + j)) 1.0 $((b + 10 * k + j)) $c $TI $WALKER ALL:0.$K"); done
        for j in $(seq 1 $NI); do q=$((b + 50 + 10 * k + j)); l+=("scripts/d107_log_job.sh pall${K}_${c}_$q 1.0 $q $c $TI $WALKER ALL:0.$K"); done
        for j in $(seq 1 $NO); do o=$((b + 100 + 10 * k + j)); l+=("scripts/d107_log_job.sh pall${K}o36_${c}_$o $KNOWN $o $c $TO $WALKER ALL:0.$K"); done
    done; done; done
printf '%s\n' "${l[@]}" > logs.txt
for K in 35 75; do for c in n 0; do
    b=${BASE[$K]}; [[ $c == n ]] || b=$((b + 200))
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do for j in $(seq 1 $NI); do echo "pall${K}_${c}_$((b + 50 + 10 * k + j))"; done; done
done; done > drop06.txt
(($(wc -l < drop06.txt) == 2 * (NN + N0) * NI)) || { echo "drop06 list wrong"; exit 1; }
st=()
for x in "stand30_n 28900 6 0.30 n" "stand30_0 28906 6 0.30 0" "stand100_n 28912 3 1.0 n"; do read -r g b k cap c <<< "$x"
    for j in $(seq 1 $k); do st+=("scripts/d107_log_job.sh ${g}_$((b + j)) $cap $((b + j)) $c $TI $WALKER"); done; done
printf '%s\n' "${st[@]}" > logs_stand.txt
fl() { ls -d logs/pall*_28???/finished.txt 2>/dev/null | wc -l; }
[[ $(fl) == ${#l[@]} ]] || slot "${l[@]}"
[[ $(fl) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
fs() { ls -d stand/*/finished.txt 2>/dev/null | wc -l; }
[[ $(fs) == ${#st[@]} ]] || LOGROOT=stand SPEEDS="0.0 0.0" slot "${st[@]}"
[[ $(fs) == ${#st[@]} ]] || { echo "missing stand logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]} + ${#st[@]} stand)"
for f in logs/pall*/truth.txt; do grep -q " ALL:0\.[37]5 friction=0.5,add_mass=1.5,delay=1 \| ALL:0\.[37]5 none " "$f" || { echo "truth check failed $f"; exit 1; }; done
grep -q " restand" logs/pall*/truth.txt stand/*/truth.txt && { echo "re-stand found in plain-reset logs"; exit 1; }
grep -q "speeds 0.0 0.0" stand/stand30_n_28901/truth.txt || { echo "stand speed check failed"; exit 1; }
seedcheck all || exit 1
# ---- scoring ----
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores_all.npz "/run/logs:pall*_28???" > extract_all.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -v "$D33/logs:/d33:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/F133.npz "/d33:none_*_81???,leg*_81???,pcap*_82???" > extract_f133.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -v "$D33/logs:/lcal:ro" -v "$D32/logs:/d32:ro" -w /run simdist:latest sh -c \
    "python scripts/d112_extract.py /calib /lcal /run/L_all.npz '/run/logs:pall*_28???' && python scripts/d112_extract.py /calib /lcal /run/L132.npz '/d32:none_*_68???,leg*_68???,pcap*_68???,pcap*_69???,pcap*_71???'" > extract_l.log 2>&1 || exit 1
grep -c "calibration logs \['lcal.*_828" extract_l.log | grep -qx 16 || { echo "calibration log lines (design 133 lcal) missing in extract_l.log"; exit 1; }
echo "$(date -Iseconds) finished scoring"
# ---- I-2 identification and routing (cap line), ranges, retraining ----
: > identification.txt
for K in 35 75; do
    docker run --rm -e "D102_CLASS=$CLASS" -e D130_DROP06=/run/drop06.txt -e D132_VOTE=$VOTE -v "$root:/run" -w /run simdist:latest python scripts/d117_identify.py scores_all.npz identification_a$K.json 0.$K ${BASE[$K]} $((BASE[$K] + 200)) $NN $N0 $NI $TI $NO $TO $KNOWN pall pall${K}o $READ >> identification.txt 2>&1 || exit 1
done
python3 scripts/d100_ranges.py "$td" 134 > ranges.txt || exit 1
python3 scripts/d127_route.py "$root" "$root/routed" > routes.txt || exit 1
echo "$(date -Iseconds) finished identification: $(tail -1 routes.txt)"
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d134 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d134_k* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
echo "$(date -Iseconds) finished retraining ($(grep -vc '^none$' retrain.txt) jobs)"
# ---- integration (d134_integrate.py) ----
IE=(-e "D108_SETTING=$CLASS $TI" -e D132_VOTE=$VOTE -e D130_CONFIRM_S03=1 -e "D134_LEG_SET=$LEGSET")
docker run --rm "${IE[@]}" -v "$root:/run" -v "$D32:/d32:ro" -w /run simdist:latest python scripts/d134_integrate.py /d32/scores_free.npz,/d32/scores.npz /run/L132.npz \
    /d32/routed/identification_0.30.json /d32/routed/identification_0.33.json /d32/routed/identification_0.36.json /d32/routed/identification_0.43.json > integ132.tmp 2>&1 && mv integ132.tmp integ132.txt || exit 1
docker run --rm "${IE[@]}" -v "$root:/run" -v "$D33:/d33:ro" -w /run simdist:latest python scripts/d134_integrate.py /run/F133.npz /d33/scores_test.npz > integ133.tmp 2>&1 && mv integ133.tmp integ133.txt || exit 1
docker run --rm "${IE[@]}" -e D134_SESSIONS_OUT=/run/sessions_all.json -v "$root:/run" -w /run simdist:latest python scripts/d134_integrate.py /run/scores_all.npz /run/L_all.npz \
    /run/routed/identification_a35.json /run/routed/identification_a75.json > integall.tmp 2>&1 && mv integall.tmp integall.txt || exit 1
echo "$(date -Iseconds) integration: d132 logs $(grep '^C \|^L3 ' integ132.txt | cut -d' ' -f1-3 | tr '\n' ' ')$(grep '^SESSIONS' integ132.txt); d133 logs $(grep '^A ' integ133.txt | cut -d' ' -f1-3); ALL $(grep '^SESSIONS' integall.txt)"
docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d134_stand.py stand > stand.tmp 2>&1 && mv stand.tmp stand.txt || exit 1
echo "$(date -Iseconds) stand check: $(tail -1 stand.txt)"
# ---- K2A tests under the ALL fault (D134_LEG), eval offset $OFF ----
for K in 35 75; do
    t=()
    for c in n 0; do for u in 0 1 2 3 4 5; do
        t+=("scripts/d84_job.sh D84_MEMBERS=$MN D66_NUISANCE=$NUI a${K}_d119_k099_ens $c 1.00 $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$MF D66_NUISANCE=$NUI a${K}_d95_k028_ens $c 1.00 $u $OFF"
            "scripts/d84_job.sh D84_MEMBERS=$ML D66_NUISANCE=$NUI a${K}_d122_t030_ens $c 1.00 $u $OFF"); done; done
    mapfile -t -O ${#t[@]} t < <(python3 scripts/d134_k2a.py jobs "$root" $OFF "$NUI" $K)
    printf '%s\n' "${t[@]}" > tests_a$K.txt
    D134_LEG=ALL:0.$K slot "${t[@]}"
    n=$(for x in "${t[@]}"; do set -- $x; echo "eval/$6/$7/$4_$5_s$8/finished.txt"; done | xargs ls 2>/dev/null | wc -l)
    ((n == ${#t[@]})) || { echo "missing tests a$K ($n of ${#t[@]})"; exit 1; }
    for x in "${t[@]}"; do set -- $x  # the eval log is run.<time>.log (d84e_ev_job.sh); no pipe into grep -q (pipefail + SIGPIPE)
        grep -q "D134 evaluation K_p fault ALL:0.$K" eval/$6/$7/$4_$5_s$8/run.*.log || { echo "ALL fault line missing: eval/$6/$7/$4_$5_s$8"; exit 1; }; done
    docker run --rm --user "$(id -u):$(id -g)" -e "D127_RP=$RP" -v "$root:/run" -w /run/scripts simdist:latest python d127_guard.py /run a${K}_d128_g_ens $OFF /run a${K}_d95_k028_ens /run a${K}_d122_t030_ens 1.00 > guard_a$K.tmp 2>&1 && mv guard_a$K.tmp guard_a$K.txt || { echo "guard failed (a$K)"; exit 1; }
done
echo "$(date -Iseconds) finished tests"
docker run --rm -v "$root:/run" -w /run/scripts simdist:latest python d134_k2a.py report /run $OFF /run/sessions_all.json > k2a.tmp 2>&1 && mv k2a.tmp k2a.txt || exit 1
yn() { grep -q "^$1 met" "$2" && echo 만족 || echo 불만족; }
C=$(yn C integ132.txt); L3=$(yn L3 integ132.txt); A=$(yn A integ133.txt); K2A=$(yn K2A k2a.txt)
grep -q '^SESSIONS fired 0 of 28$' integ132.txt && KF=만족 || KF=불만족
grep -q 'K2 만족' "$D32/verdict.txt" 2>/dev/null || grep -q 'K2F 만족' "$D32/verdict.txt" || { echo "design 132 K2F not met in its verdict"; exit 1; }
if [[ $C == 만족 && $L3 == 만족 && $KF == 만족 && $A == 만족 && $K2A == 만족 ]]; then v=PASS; else v=FAIL; fi
echo "C $C · L3 $L3 · K2F-I $KF · A $A · K2A $K2A · stand $(tail -1 stand.txt) VERDICT $v" > verdict.txt
echo "$(date -Iseconds) finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
