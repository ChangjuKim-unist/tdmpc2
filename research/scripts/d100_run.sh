#!/usr/bin/env bash
# Design 100 driver (gpu1 /mnt/newssd/cjkim/td/d100/run): student-walked identification (the fixed-range ensemble U(0.28, 0.38),
# d95_k028, 4 seeds) with a residual model recalibrated on student-walked calibration walks and/or a censoring-aware size reading.
# Stage A: 16 calibration logs walked by the student (names, seeds, settings and 70 s per speed as the design-74/75 walks:
# nominal, cap 0.4, all-joint K_p 0.35 and 0.75; conditions n, 0; replicates A, B) -> d90_extract.py rescoring of the 128 design-99
# development logs with that calibration -> d100_dev.py picks one of 32 plans by the registered rule (or NONE -> stop).
# Reported only: 16 fast-command probe logs (speeds 0.9 and 1.2 m/s, caps 0.43 and 0.48, seeds 20901-20934): cap reach and falls.
# Stage B (if a plan is chosen): the design-97 end-to-end at true caps 0.33, 0.36, 0.43 on 21 fresh sessions (seeds 21011-22136,
# never collected; design 99 stopped before its stage B) and fresh evaluation seeds (offset 50000). Usage: D53_ITERS=1000 d100_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
: "${D53_ITERS:?}"
export D53_ITERS D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
CAPS="0.33 0.36 0.43" S="71 72 73 74 75 76" OFF=50000 NN=4 N0=3 NI=6 NO=6 TO=10
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
declare -A BASE=([0.33]=21000 [0.36]=21400 [0.43]=21800)  # stage B as design 97: n BASE (offset logs +100), 0 BASE + 200 (+300)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt; echo "$WALKER" > walker.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d100_* scripts/d99_* scripts/d54_slot_t.sh scripts/d97_* scripts/d96_* scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d36_collect.py scripts/d66_* scripts/d54_validate.py scripts/d53_legpatch.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }  # DESIGN PREFIX
mkdir -p checkpoints/students logs calib fast
echo "$(date -Iseconds) d100 starting"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
# ---- stage A ----
if [[ ! -s dev.txt ]]; then
    cal=()
    for x in "n 7900 7700" "0 8100 7800" "n 7910 7710" "0 8110 7810"; do read -r c b75 b74 <<< "$x"
        cal+=("scripts/d100_log_job.sh nom_${c}_$((b75 + 1)) 1.0 $((b75 + 1)) $c 70 $WALKER ALL:1.0")
        cal+=("scripts/d100_log_job.sh cap40_${c}_$((b75 + 2)) 0.4 $((b75 + 2)) $c 70 $WALKER ALL:1.0")
        cal+=("scripts/d100_log_job.sh all35_${c}_$((b75 + 3)) 1.0 $((b75 + 3)) $c 70 $WALKER ALL:0.35")
        cal+=("scripts/d100_log_job.sh all75_${c}_$((b74 + 3)) 1.0 $((b74 + 3)) $c 70 $WALKER ALL:0.75")
    done
    fst=()
    for x in "0.43 n 20900" "0.43 0 20910" "0.48 n 20920" "0.48 0 20930"; do read -r cap c b <<< "$x"
        for j in 1 2 3 4; do fst+=("scripts/d100_log_job.sh fcap${cap#0.}_${c}_$((b + j)) $cap $((b + j)) $c 10 $WALKER"); done
    done
    printf '%s\n' "${cal[@]}" > logs_calib.txt; printf '%s\n' "${fst[@]}" > logs_fast.txt
    export LOGROOT=calib; slot "${cal[@]}"; unset LOGROOT
    [[ $(ls calib/*/finished.txt | wc -l) == ${#cal[@]} ]] || { echo "missing calibration logs"; exit 1; }
    echo "$(date -Iseconds) finished calibration logs"
    export LOGROOT=fast SPEEDS="0.9 1.2"; slot "${fst[@]}"; unset LOGROOT SPEEDS
    echo "$(date -Iseconds) finished fast-command probe ($(ls fast/*/finished.txt 2>/dev/null | wc -l) of ${#fst[@]})"
    python3 scripts/d100_fast.py > fast.txt 2>&1 || true
    docker run --rm -v "$root:/run" -v $td/d99/run/logs:/d99logs:ro -w /run simdist:latest \
        python scripts/d90_extract.py /run/calib /run/calib /run/scores_dev_R.npz "/d99logs:pcap*_20???" > extract_dev.log 2>&1 || exit 1
    docker run --rm -v "$root:/run" -v $td/d99/run/scores_dev.npz:/old.npz:ro -w /run simdist:latest \
        python scripts/d100_dev.py /old.npz scores_dev_R.npz 2000 > dev.tmp 2>&1 && mv dev.tmp dev.txt || exit 1
fi
sel=$(grep '^SELECTED' dev.txt)
echo "$(date -Iseconds) stage A: $sel"
if [[ $sel == "SELECTED NONE" ]]; then cat dev.txt fast.txt > report.txt; date -Iseconds > finished.txt; exit 0; fi
MODEL=$(sed -E 's/.*model (old|R) .*/\1/' <<< "$sel"); TI=$(sed -E 's/.*ident 6x([0-9]+)s.*/\1/' <<< "$sel")
OP=$(sed -E 's/.*offset (P48|P36) .*/\1/' <<< "$sel"); READ=$(sed -E 's/.*read ([a-z0-9.]+)$/\1/' <<< "$sel")
case $OP in P48) KNOWN=0.48;; P36) KNOWN=0.36;; *) echo "bad selection"; exit 1;; esac
if [[ $MODEL == R ]]; then C74=$root/calib C75=$root/calib; else C74=$td/d74/run/logs C75=$td/d75/run/logs; fi
echo "caps $CAPS bases 21000 21400 21800 sessions n $NN 0 $N0 ident $NI x $TI s (student) offset $NO x $TO s $OP known $KNOWN model $MODEL read $READ floor 0.28 eval_offset $OFF rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS" > params.txt
# ---- stage B ----
for s in 1 2 3; do cpst d95 d95_t_p$s; cpst d96 d96_t036_p$s; cpst d96 d96_t043_p$s; done
for s in 1 2 3 4; do cpst d96 d96_broad_p$s; done
printf '0.33 d95_t\n0.36 d96_t036\n0.43 d96_t043\n' > refs.txt
echo "0.28 1.00 d96_broad" > broad.txt
l=()
for cap in $CAPS; do for c in n 0; do
    b=${BASE[$cap]}; [[ $c == n ]] || b=$((b + 200))
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do
        for j in $(seq 1 $NI); do l+=("scripts/d100_log_job.sh pcap${cap#0.}_${c}_$((b + 10 * k + j)) $cap $((b + 10 * k + j)) $c $TI $WALKER"); done
        for j in $(seq 1 $NO); do o=$((b + 100 + 10 * k + j)); l+=("scripts/d100_log_job.sh pcap${KNOWN#0.}_${c}_$o $KNOWN $o $c $TO $WALKER"); done
    done; done; done
printf '%s\n' "${l[@]}" > logs.txt
slot "${l[@]}"
[[ $(ls -d logs/*_2[12]???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs"
docker run --rm -v "$root:/run" -v $C74:/c74:ro -v $C75:/c75:ro -w /run simdist:latest \
    python scripts/d90_extract.py /c74 /c75 /run/scores.npz "/run/logs:*_21???,*_22???" > extract.log 2>&1 || exit 1
: > identification.txt
for cap in $CAPS; do
    docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d100_identify.py scores.npz identification_$cap.json $cap ${BASE[$cap]} $((BASE[$cap] + 200)) $NN $N0 $NI $TI $NO $TO $KNOWN pcap pcap $READ >> identification.txt 2>&1 || exit 1
done
echo "$(date -Iseconds) finished identification"
python3 scripts/d100_ranges.py "$td" > ranges.txt || exit 1
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d100 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d100_* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
for p in d95_t d96_t036 d96_t043; do for s in 1 2 3; do for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t t < <(NUI="$NUI" OFF=$OFF python3 scripts/d100_tests.py)
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
echo "$(date -Iseconds) finished tests"
docker run --rm -e "D96_TITLE=고정 범위 학생의 식별 걷기, 재보정 (설계 100)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run /run/report $OFF > report.txt 2>&1
python3 scripts/d100_safety.py > safety.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
