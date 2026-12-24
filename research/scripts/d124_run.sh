#!/usr/bin/env bash
# Design 124 driver (gpu1 /mnt/newssd/cjkim/td/d124/run): design 122 rule 2 (the fixed-fallback family stopped). Design 117 decision
# unchanged; routing by d124_route.py: a confirmed cap with read size c > 0.30 -> its identified range (design 117); a confirmed cap with
# c <= 0.30 or any other fault outcome -> a U(0.28, 0.32) specialist matched to the session's nuisance class from its offset walk
# (A.offset >= 0.105 -> H = d124_h030, trained with the heavy-nuisance DR fric 0.4-0.6, mass +1.0-2.0 kg, delay 1.0; else L =
# d122_t030, design-98 recipe, PPO seeds 4-7); first-set none -> nominal (d119_k099). Stage A (no new logs): train H (PPO seeds 1-4,
# d93_slotjob.sh), test it at the four caps x n/0 on the design-117 evaluation seeds (offset 85000); d124_select.py: GO if H is
# non-inferior to P at 0.30 n and L (design-122 tests) at 0.30 0; else stop. Stage B, fresh sessions: fault-free 24 and FL/RR K_p 0 12
# per condition (95001-95512); 28 cap sessions (BASE 96000/96400/96800/97200, second sets b + 50 + 10 k + j, offsets b + 100 + 10 k + j);
# eval offset 90000. Slot locks shared (D54_LOCKDIR). Usage: D53_ITERS=1000 d124_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D54_LOCKDIR=${D54_LOCKDIR:-$td/d107/run}
D14=$td/d114/run
: "${D53_ITERS:?}"
export D53_ITERS D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
HNDR="fric=0.4:0.6,mass=1.0:2.0,delay=1.0"  # heavy-nuisance DR of the specialist H
export SPEEDS="0.9 1.2"
CAPS="0.30 0.33 0.36 0.43" S="71 72 73 74 75 76" OFF=90000 NN=4 N0=3 NI=6 NO=6
CLASS="0.997 1.05 1000000000" TI=10 TO=10 KNOWN=0.36 READ=lb0.002
WALKER=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
declare -A BASE=([0.30]=96000 [0.33]=96400 [0.36]=96800 [0.43]=97200)
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt; echo "$WALKER speeds $SPEEDS model F_V from d114 logs/v* (start-varied, 4 seeds per type) vary confirmation walk, size from 12 logs, nuisance-matched specialist routing (d124_route.py: H d124_h030 / L d122_t030)" > walker.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d124_* scripts/d122_* scripts/d119_* scripts/d117_* scripts/d116_* scripts/d114_* scripts/d111_* scripts/d108_* scripts/d107_vary_log.py scripts/d107_log_job.sh scripts/d107_seed_audit.py scripts/d102_* scripts/d101_* scripts/d100_* scripts/d99_* scripts/d54_slot_t.sh scripts/d97_* scripts/d96_* scripts/d94_* scripts/d93_* scripts/d90_lib.py scripts/d90_extract.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d77_identify.py scripts/d78_identify.py scripts/d71_* scripts/d70_pilot.py scripts/d67_* scripts/d36_collect.py scripts/d66_* scripts/d54_validate.py scripts/d53_legpatch.py scripts/d37_*.py > sources.sha256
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
echo "$(date -Iseconds) d124 starting (slot locks in $D54_LOCKDIR)"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; cpst d96 d96_broad_p$s; cpst d119 d119_k099_p$s; done
for s in 1 2 3; do cpst d95 d95_t_p$s; cpst d96 d96_t036_p$s; cpst d96 d96_t043_p$s; cpst d103 d98_t030_p$s; done
printf '0.30 d98_t030\n0.33 d95_t\n0.36 d96_t036\n0.43 d96_t043\n' > refs.txt
echo "0.28 1.00 d96_broad" > broad.txt
echo "caps $CAPS bases 96000 96400 96800 97200 sessions n $NN 0 $N0 ident $NI x $TI s (student, speeds $SPEEDS, start variation) offset $NO x $TO s P36 known $KNOWN model F_V read $READ class $CLASS confirmation walk (second set b+50+10k+j), size from both sets floor 0.28, routing: confirmed cap with c <= 0.30 or not none and not confirmed cap -> specialist H (offset >= 0.105) or L; nominal d119_k099 U(0.99, 1.00) (design 119) H d124_h030 U(0.28, 0.32) heavy NDR $HNDR PPO seeds 1-4, L d122_t030 U(0.28, 0.32) PPO seeds 4-7 eval_offset $OFF rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS free 95001-95124 legs 95201-95512" > params.txt
# ---- stage A: specialist H (heavy-nuisance DR), development tests on the design-117 evaluation seeds ----
D17=$td/d117/run; D22=$td/d122/run
ML=d122_t030_p4,d122_t030_p5,d122_t030_p6,d122_t030_p7
MH=d124_h030_p1,d124_h030_p2,d124_h030_p3,d124_h030_p4
for s in 4 5 6 7; do cpst d122 d122_t030_p$s; done
if [[ ! -s select.txt ]]; then
    tr=(); for s in 1 2 3 4; do tr+=("scripts/d93_slotjob.sh none $s 0.28 0.32 d124_h030_p$s $S"); done
    printf '%s\n' "${tr[@]}" > train_a.txt
    (export D67_NDR="$HNDR"; slot "${tr[@]}")
    for s in 1 2 3 4; do check d124_h030_p$s $s 028_032 || exit 1; [[ $(cat d124_h030_p${s}_028_032/ndr.txt) == "$HNDR" ]] || { echo "heavy NDR check failed p$s"; exit 1; }; done
    for s in 1 2 3 4; do for u in $S; do test -s checkpoints/students/d119_k099_p${s}_$u/params.pkl || { echo "missing nominal student d119_k099_p${s}_$u"; exit 1; }; done; done
    echo "$(date -Iseconds) finished training (specialist H)"
    ta=(); for cap in $CAPS; do for c in n 0; do for u in 0 1 2 3 4 5; do
        ta+=("scripts/d84_job.sh D84_MEMBERS=$MH D66_NUISANCE=$NUI d124_h030_ens $c $cap $u 85000"); done; done; done
    printf '%s\n' "${ta[@]}" > tests_a.txt
    slot "${ta[@]}"
    n=$(ls -d eval/*/*/d124_h030_ens_*_s85000/finished.txt 2>/dev/null | wc -l)
    ((n == ${#ta[@]})) || { echo "missing stage A tests ($n of ${#ta[@]})"; exit 1; }
    docker run --rm -v "$root:/run" -v "$D17:/d17:ro" -v "$D22:/d22:ro" -w /run/scripts simdist:latest python d124_select.py /d17 /d22 /run 85000 > select.tmp 2>&1 && mv select.tmp select.txt || exit 1
fi
sel=$(grep '^STAGE_A' select.txt)
echo "$(date -Iseconds) stage A: $sel"
if [[ $sel != "STAGE_A GO" ]]; then cp select.txt report.txt; echo "VERDICT STOP (stage A)" >> report.txt; date -Iseconds > finished.txt; exit 0; fi
# ---- stage B: logs ----
l=()
for x in "none 95000 24 ALL:1.0" "legFL0 95200 12 FL:0" "legRR0 95400 12 RR:0"; do read -r g b k leg <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for j in $(seq 1 $k); do l+=("scripts/d107_log_job.sh ${g}_${c}_$((bb + j)) 1.0 $((bb + j)) $c 10 $WALKER $leg"); done
    done
done
for cap in $CAPS; do for c in n 0; do
    b=${BASE[$cap]}; [[ $c == n ]] || b=$((b + 200))
    for k in $(seq 1 $([[ $c == n ]] && echo $NN || echo $N0)); do
        for j in $(seq 1 $NI); do l+=("scripts/d107_log_job.sh pcap${cap#0.}_${c}_$((b + 10 * k + j)) $cap $((b + 10 * k + j)) $c $TI $WALKER"); done
        for j in $(seq 1 $NI); do q=$((b + 50 + 10 * k + j)); l+=("scripts/d107_log_job.sh pcap${cap#0.}_${c}_$q $cap $q $c $TI $WALKER"); done
        for j in $(seq 1 $NO); do o=$((b + 100 + 10 * k + j)); l+=("scripts/d107_log_job.sh pcap${KNOWN#0.}_${c}_$o $KNOWN $o $c $TO $WALKER"); done
    done; done; done
printf '%s\n' "${l[@]}" > logs.txt
slot "${l[@]}"
[[ $(ls logs/none_*_95???/finished.txt logs/leg*_95???/finished.txt logs/pcap*_96???/finished.txt logs/pcap*_97???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs (${#l[@]})"
seedcheck all || exit 1
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores_free.npz "/run/logs:none_*_95???,legFL0_*_95???,legRR0_*_95???" > extract_free.log 2>&1 || exit 1
docker run --rm -v "$root:/run" -v "$D14:/d14:ro" -w /run simdist:latest \
    python scripts/d114_extract.py /d14/logs /run/scores.npz "/run/logs:pcap*_96???,pcap*_97???" > extract.log 2>&1 || exit 1
echo "$(date -Iseconds) finished scoring"
read -r ca cm cn <<< "$CLASS"
docker run --rm -e "D108_SETTING=$ca $cm $cn $TI" -v "$root:/run" -w /run simdist:latest python scripts/d119_stage_a.py scores_free.npz 2000 > stage_a.tmp 2>&1 && mv stage_a.tmp stage_a.txt || exit 1
echo "$(date -Iseconds) $(grep '^A ' stage_a.txt) · $(grep '^C ' stage_a.txt | cut -d' ' -f1-2)"
: > identification.txt
for cap in $CAPS; do
    docker run --rm -e "D102_CLASS=$CLASS" -v "$root:/run" -w /run simdist:latest python scripts/d117_identify.py scores.npz identification_$cap.json $cap ${BASE[$cap]} $((BASE[$cap] + 200)) $NN $N0 $NI $TI $NO $TO $KNOWN pcap pcap $READ >> identification.txt 2>&1 || exit 1
done
python3 scripts/d124_route.py "$root" "$root/routed" > routes.txt || exit 1
echo "$(date -Iseconds) finished identification: $(tail -1 routes.txt)"
python3 scripts/d100_ranges.py "$td" 124 > ranges.txt || exit 1
j=()
for s in 1 2 3 4; do while read -r lo hi p; do
    d=${p%%_*}
    if [[ $d != d124 ]]; then cpst $d ${p}_p$s; else j+=("scripts/d93_slotjob.sh none $s $lo $hi ${p}_p$s $S"); fi
done < ranges.txt; done
printf '%s\n' "${j[@]:-none}" > retrain.txt
if ((${#j[@]})); then slot "${j[@]}"; fi
echo "$(date -Iseconds) finished retraining"
while read -r lo hi p; do for s in 1 2 3 4; do
    if [[ $p == d124_* ]]; then check ${p}_p$s $s $(tag $lo $hi) || exit 1; fi
    for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done
done; done < ranges.txt
for p in d95_t d96_t036 d96_t043 d98_t030; do for s in 1 2 3; do for u in $S; do test -s "checkpoints/students/${p}_p${s}_$u/params.pkl" || { echo "missing student ${p}_p${s}_$u"; exit 1; }; done; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t t < <(NUI="$NUI" OFF=$OFF python3 scripts/d100_tests.py)
for c in n 0; do for u in 0 1 2 3 4 5; do
    t+=("scripts/d84_job.sh D84_MEMBERS=$MH D66_NUISANCE=$NUI d124_h030_ens $c 1.00 $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$ML D66_NUISANCE=$NUI d122_t030_ens $c 1.00 $u $OFF"
        "scripts/d84_job.sh D84_MEMBERS=d119_k099_p1,d119_k099_p2,d119_k099_p3,d119_k099_p4 D66_NUISANCE=$NUI d119_k099_ens $c 1.00 $u $OFF"); done; done
for cap in $CAPS; do for c in n 0; do for u in 0 1 2 3 4 5; do
    t+=("scripts/d84_job.sh D84_MEMBERS=$MH D66_NUISANCE=$NUI d124_h030_ens $c $cap $u $OFF" "scripts/d84_job.sh D84_MEMBERS=$ML D66_NUISANCE=$NUI d122_t030_ens $c $cap $u $OFF"); done; done; done
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
n=$(ls -d eval/*/*/*_s$OFF/finished.txt 2>/dev/null | wc -l)
((n == ${#t[@]})) || { echo "missing tests ($n of ${#t[@]})"; exit 1; }
echo "$(date -Iseconds) finished tests"
docker run --rm -e "D96_CAPS=$CAPS" -e "D96_TITLE=설계 124 · 경로 나눔 (K2F)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run/routed /run/report_routed $OFF > report_routed.txt 2>&1
docker run --rm -e "D96_CAPS=$CAPS" -e "D96_TITLE=설계 124 · 경로 나눔 없이 (설계 117 꼴 K2, 적기만 함)" -v "$root:/run" -w /run/scripts simdist:latest python d96_report.py /run /run/report $OFF > report.txt 2>&1
python3 scripts/d116_safety.py > safety.txt 2>&1
for x in "H d124_h030" "L d122_t030"; do read -r w p <<< "$x"; echo "## 전용 정책 $w ($p)"
    docker run --rm -e "D119_FALLBACK=0.28 0.32 $p" -v "$root:/run" -w /run/scripts simdist:latest python d119_cost.py /run $OFF /run/stage_a.txt 2>&1; done > cost.txt
A=$(grep -q '^A met' stage_a.txt && echo 만족 || echo 불만족); C=$(grep -q '^C met' stage_a.txt && echo 만족 || echo 불만족)
V=$(grep -o 'V [^,]*' report_routed.txt | head -1 | cut -d' ' -f2); K=$(grep -o 'K2 [^)]*' report_routed.txt | head -1 | cut -d' ' -f2)
SS=$(grep -q '^S met' safety.txt && echo 만족 || echo 불만족)
if [[ $A == 만족 && $C == 만족 && $V == 만족 && $K == 만족 && $SS == 만족 ]]; then v=PASS; else v=FAIL; fi
echo "A $A · C $C · V $V · K2F $K · S $SS · (경로 없이 $(grep -o 'K2 [^)]*' report.txt | head -1)) VERDICT $v" > verdict.txt
echo "$(date -Iseconds) finished report: $(cat verdict.txt)"
date -Iseconds > finished.txt
