#!/usr/bin/env bash
# Design 115 driver (gpu1 /mnt/newssd/cjkim/td/d115/run): design 114 rule 2, the size gate on the cap decision. A "cap" class is
# final only if the read size (offset-corrected) is <= 0.55, else "none". Model F_V (design 114, refitted from the design-114
# calibration walks, read-only) everywhere.
# Stage A: no new logs. d115_dev.py on the design-114 development scores (read-only: d114 scores_dev.npz, scores_free_dev.npz);
# fault-free and leg sets get offset sets from the development cap logs. SELECTED NONE -> stop.
# Stage B as design 114 with fresh seeds: fault-free 24 and FL/RR K_p 0 12 per condition (51001-51512) for A; 28 cap sessions
# (0.30/0.33/0.36/0.43, n 4 + 0 3; BASE 52000/52400/52800/53200), eval offset 83000; distinctness check; scores (model F_V);
# A (d115_stage_a.py: gate with offset sets from this design's offset logs), identification d115_identify.py (gate), ranges
# (prefix d115_), retraining if needed, tests; V/K2 (d96_report.py), S (d108_safety.py).
# Slot locks shared (D54_LOCKDIR). Usage: D53_ITERS=1000 d115_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
D14=$td/d114/run; export D115_GATE=0.55
: "${D53_ITERS:?}"
export D53_ITERS D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
export SPEEDS="0.9 1.2"
CAPS="0.30 0.33 0.36 0.43" S="71 72 73 74 75 76" OFF=83000 NN=4 N0=3 NI=6 NO=6
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
declare -A BASE=([0.30]=52000 [0.33]=52400 [0.36]=52800 [0.43]=53200)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt; echo "$WALKER speeds $SPEEDS model F_V from d114 logs/v* (start-varied, 4 seeds per type) vary gate $D115_GATE" > walker.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d115_* scripts/d114_* scripts/d111_* scripts/d108_* scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d102_* scripts/d101_* scripts/d100_* scripts/d99_* scripts/d54_slot_t.sh scripts/d97_* scripts/d96_* scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d36_collect.py scripts/d66_* scripts/d54_validate.py scripts/d53_legpatch.py scripts/d37_*.py > sources.sha256
sha256sum $D14/scores_dev.npz $D14/scores_free_dev.npz $D14/logs/v*/s0?/observations.npz > dev_scores.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
check() {  # PREFIX_p SEED TAG
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_$((4998 + D53_ITERS)).pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
seedcheck() {  # TAG
    docker run --rm -v "$root:/x/run:ro" -w /x/run simdist:latest python scripts/d107_seed_audit.py /x run > seed_audit_$1.txt 2>&1 || { echo "seed audit failed"; return 1; }
    python3 scripts/d108_seedcheck.py < seed_audit_$1.txt > seedcheck_$1.txt || { echo "seed check failed: $(tail -1 seedcheck_$1.txt)"; return 1; }
    echo "$(date -Iseconds) $1 $(tail -1 seedcheck_$1.txt)"; }
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d115 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
# ---- stage A ----
if [[ ! -s dev.txt ]]; then
    docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest python scripts/d115_dev.py /d14/scores_dev.npz /d14/scores_free_dev.npz 2000 > dev.tmp 2>&1 && mv dev.tmp dev.txt || exit 1
fi
sel=$(grep '^SELECTED ' dev.txt)
echo "$(date -Iseconds) stage A: $(grep '^SELECTED_CLASS' dev.txt) $sel"
if [[ $sel == "SELECTED NONE" ]]; then cp dev.txt report.txt; date -Iseconds > finished.txt; exit 0; fi
CLASS=$(grep '^SELECTED_CLASS' dev.txt | cut -d' ' -f2-)
TI=$(sed -E 's/.*ident 6x([0-9]+)s.*/\1/' <<< "$sel"); OP=$(sed -E 's/.*offset (P48|P36) .*/\1/' <<< "$sel"); READ=$(sed -E 's/.*read ([a-z0-9.]+)$/\1/' <<< "$sel")
case $OP in P48) KNOWN=0.48;; P36) KNOWN=0.36;; *) echo "bad selection"; exit 1;; esac
TO=10
echo "caps $CAPS bases 52000 52400 52800 53200 sessions n $NN 0 $N0 ident $NI x $TI s (student, speeds $SPEEDS, start variation) offset $NO x $TO s $OP known $KNOWN model F_V read $READ class $CLASS gate $D115_GATE floor 0.28 eval_offset $OFF rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS free 51001-51124 legs 51201-51512" > params.txt
# ---- stage B ----
for s in 1 2 3 4; do cpst d96 d96_broad_p$s; done
for s in 1 2 3; do cpst d95 d95_t_p$s; cpst d96 d96_t036_p$s; cpst d96 d96_t043_p$s; cpst d103 d98_t030_p$s; done
printf '0.30 d98_t030\n0.33 d95_t\n0.36 d96_t036\n0.43 d96_t043\n' > refs.txt
echo "0.28 1.00 d96_broad" > broad.txt
l=()
for x in "none 51000 24 ALL:1.0" "legFL0 51200 12 FL:0" "legRR0 51400 12 RR:0"; do read -r g b k leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 $k); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
: > offsets.tmp
for cap in $CAPS; do for c in n 0; do
    b=${BASE[$cap]}; [[ $c == n ]] || b=$((b + 200))
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do
        for j in $(seq 1 $NI); do l+=("scripts/d107_log_job.sh pcap${cap#0.}_${c}_$((b + 10 * k + j)) $cap $((b + 10 * k + j)) $c $TI $WALKER"); done
        for j in $(seq 1 $NO); do o=$((b + 100 + 10 * k + j)); l+=("scripts/d107_log_job.sh pcap${KNOWN#0.}_${c}_$o $KNOWN $o $c $TO $WALKER"); echo "pcap${KNOWN#0.}_${c}_$o" >> offsets.tmp; done
    done; done; done
printf '%s\n' "${l[@]}" > logs.txt
mv offsets.tmp offsets.txt
slot "${l[@]}"
[[ $(ls logs/none_*_51???/finished.txt logs/leg*_51???/finished.txt logs/pcap*_52???/finished.txt logs/pcap*_53???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
seedcheck all || exit 1
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores_free.npz "/run/logs:none_*_51???,legFL0_*_51???,legRR0_*_51???" > extract_free.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores.npz "/run/logs:pcap*_52???,pcap*_53???" > extract.log 2>&1 || exit 1
echo "$(date -Iseconds) finished scoring"
read -r ca cm cn <<< "$CLASS"
docker run --rm -e "D108_SETTING=$ca $cm $cn $TI" -e "D115_PLAN=$KNOWN $READ" -e D115_GATE -v "$root:/run" -w /run simdist:latest python scripts/d115_stage_a.py scores_free.npz scores.npz offsets.txt 2000 > stage_a.tmp 2>&1 && mv stage_a.tmp stage_a.txt || exit 1
echo "$(date -Iseconds) $(grep '^A ' stage_a.txt)"
: > identification.txt
for cap in $CAPS; do
    docker run --rm -e "D102_CLASS=$CLASS" -e D115_GATE -v "$root:/run" -w /run simdist:latest python scripts/d115_identify.py scores.npz identification_$cap.json $cap ${BASE[$cap]} $((BASE[$cap] + 200)) $NN $N0 $NI $TI $NO $TO $KNOWN pcap pcap $READ >> identification.txt 2>&1 || exit 1
done
echo "$(date -Iseconds) finished identification"
python3 scripts/d100_ranges.py "$td" 115 > ranges.txt || exit 1
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d115 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d115_* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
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
docker run --rm -e "D96_CAPS=$CAPS" -e "D96_TITLE=상한 판정에 크기 문턱 0.55 (설계 115)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run /run/report $OFF > report.txt 2>&1
python3 scripts/d108_safety.py > safety.txt 2>&1
{ grep '^A ' stage_a.txt; grep -o 'V [^,]*, K2 [^)]*' report.txt | head -1; tail -1 safety.txt; } > verdict.txt
echo "$(date -Iseconds) finished report: $(tr '\n' ' ' < verdict.txt)"
date -Iseconds > finished.txt
