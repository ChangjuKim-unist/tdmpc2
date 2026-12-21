#!/usr/bin/env bash
# Design 102 driver (gpu1 /mnt/newssd/cjkim/td/d102/run): walker-matched thresholds for the design-72 class rule. Same walker
# (fixed-range student ensemble U(0.28, 0.38), d95_k028, 4 seeds), speeds 0.9/1.2 m/s and model F (design-101 calibration walks,
# read-only from d101/run/calib) as design 101.
# Stage A: 96 new development logs, 10 s per slot: fault-free (cap 1.0) 24 per condition (seeds 24001-24024 n, 24101-24124 0), leg
# FL K_p 0 and RR K_p 0 12 per condition (FL 24201-24212 n, 24301-24312 0; RR 24401-24412 n, 24501-24512 0) -> d102_dev.py with the
# design-101 development scores picks a class setting and one of 16 plans (or NONE -> stop).
# Stage B (if chosen): the design-101 stage B (21 fresh sessions, seeds 21011-22136, eval offset 50000) with the chosen class
# thresholds (d102_identify.py). Usage: D53_ITERS=1000 d102_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
CAL=$td/d101/run/calib; DEV=$td/d101/run/scores_dev.npz
: "${D53_ITERS:?}"
export D53_ITERS D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
export SPEEDS="0.9 1.2"
CAPS="0.33 0.36 0.43" S="71 72 73 74 75 76" OFF=50000 NN=4 N0=3 NI=6 NO=6 TO=10
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
declare -A BASE=([0.33]=21000 [0.36]=21400 [0.43]=21800)  # stage B as design 97: n BASE (offset logs +100), 0 BASE + 200 (+300)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt; echo "$WALKER speeds $SPEEDS calibration $CAL" > walker.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum $DEV > dev101.sha256
sha256sum scripts/d102_* scripts/d101_* scripts/d100_* scripts/d99_* scripts/d54_slot_t.sh scripts/d97_* scripts/d96_* scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d36_collect.py scripts/d66_* scripts/d54_validate.py scripts/d53_legpatch.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }  # DESIGN PREFIX
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d102 starting"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
# ---- stage A ----
if [[ ! -s dev.txt ]]; then
    a=()
    for x in "none 24000 24 ALL:1.0" "legFL0 24200 12 FL:0" "legRR0 24400 12 RR:0"; do read -r g b k leg <<< "$x"
        for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
            for j in $(seq 1 $k); do a+=("scripts/d100_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
        done
    done
    printf '%s\n' "${a[@]}" > logs_dev.txt
    slot "${a[@]}"
    [[ $(ls logs/{none,legFL0,legRR0}_*_24???/finished.txt 2>/dev/null | wc -l) == ${#a[@]} ]] || { echo "missing development logs"; exit 1; }
    echo "$(date -Iseconds) finished development logs"
    docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
        python scripts/d90_extract.py /calib /calib /run/scores_free.npz "/run/logs:none_*_24???,legFL0_*_24???,legRR0_*_24???" > extract_dev.log 2>&1 || exit 1
    docker run --rm -v "$root:/run" -v "$DEV:/dev101.npz:ro" -w /run simdist:latest python scripts/d102_dev.py /dev101.npz scores_free.npz 2000 > dev.tmp 2>&1 && mv dev.tmp dev.txt || exit 1
fi
sel=$(grep '^SELECTED ' dev.txt)
echo "$(date -Iseconds) stage A: $(grep '^SELECTED_CLASS' dev.txt) $sel"
if [[ $sel == "SELECTED NONE" ]]; then cp dev.txt report.txt; date -Iseconds > finished.txt; exit 0; fi
CLASS=$(grep '^SELECTED_CLASS' dev.txt | cut -d' ' -f2-)
TI=$(sed -E 's/.*ident 6x([0-9]+)s.*/\1/' <<< "$sel"); OP=$(sed -E 's/.*offset (P48|P36) .*/\1/' <<< "$sel"); READ=$(sed -E 's/.*read ([a-z0-9.]+)$/\1/' <<< "$sel")
case $OP in P48) KNOWN=0.48;; P36) KNOWN=0.36;; *) echo "bad selection"; exit 1;; esac
echo "caps $CAPS bases 21000 21400 21800 sessions n $NN 0 $N0 ident $NI x $TI s (student, speeds $SPEEDS) offset $NO x $TO s $OP known $KNOWN model F read $READ class $CLASS floor 0.28 eval_offset $OFF rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS" > params.txt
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
[[ $(ls -d logs/pcap*_2[12]???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs"
docker run --rm -v "$root:/run" -v "$CAL:/calib:ro" -w /run simdist:latest \
    python scripts/d90_extract.py /calib /calib /run/scores.npz "/run/logs:pcap*_21???,pcap*_22???" > extract.log 2>&1 || exit 1
: > identification.txt
for cap in $CAPS; do
    docker run --rm -e "D102_CLASS=$CLASS" -v "$root:/run" -w /run simdist:latest python scripts/d102_identify.py scores.npz identification_$cap.json $cap ${BASE[$cap]} $((BASE[$cap] + 200)) $NN $N0 $NI $TI $NO $TO $KNOWN pcap pcap $READ >> identification.txt 2>&1 || exit 1
done
echo "$(date -Iseconds) finished identification"
python3 scripts/d100_ranges.py "$td" 102 > ranges.txt || exit 1
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d102 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d102_* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
for p in d95_t d96_t036 d96_t043; do for s in 1 2 3; do for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t t < <(NUI="$NUI" OFF=$OFF python3 scripts/d100_tests.py)
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
echo "$(date -Iseconds) finished tests"
docker run --rm -e "D96_TITLE=고정 범위 학생의 빠른 식별 걷기, 걸음에 맞춘 종류 판정 (설계 102)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run /run/report $OFF > report.txt 2>&1
python3 scripts/d100_safety.py > safety.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
