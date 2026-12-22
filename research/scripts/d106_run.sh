#!/usr/bin/env bash
# Design 106 driver (gpu1 /mnt/newssd/cjkim/td/d106/run): per-hypothesis teacher distillation of the identification walker.
# A. Leg teachers L1-L4 (d106_teacher.sh: PPO seeds 1-4, 1000 iterations from model_4999, every reset one leg at K_p U(0, 0.5) with the
#    nominal cap, nuisance DR as design 95, design-62 hold; export, record, process).
# Gate. Each leg teacher walks identification logs (d106_tlog_job.sh) with FL/RR K_p 0, nuisance n/0, on the design-104 seeds
#    (26401-26712; teacher 1 + SEED % 4) at 0.9/1.2 m/s (d106_gate.py). Both slots <= 0.25 walking falls per log in every cell:
#    speeds 0.9/1.2. Only the 0.9 slot: speeds 0.6/0.9. The 0.9 slot fails: the same logs at 0.3/0.6 m/s; both slots pass: speeds
#    0.3/0.6, else stop (the leg teacher cannot walk; no stage B).
# B. Students V (d106_slotjob.sh -> d106_retrain.sh): design 95's BC student and cap teacher S, replay = cap + leg teacher recordings,
#    6 pooled DAgger rounds (12 starts per speed, 3000 fit steps, students 71-76) on the d105_mix mixture (P_LEG 1/2) at the gate's
#    speeds; cap rows labelled by design 95's teacher S, leg rows by L_S. Students d106_v_pS_7U.
# Logs (gate speeds, 10 s each): V on FL/RR K_p 0 (seeds 26401-26712), c30, c43, none (27001-27506, 6 per condition) and A35
#    (27601-27704, 4, recorded only). At 0.9/1.2 R's logs are design 104's (leg) and design 105's (cap, A35), W's design 105's; at
#    other speeds R walks the same seeds here.
# Report: d106_walk.py (V1-V3).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D53_ITERS=1000 D62_HOLD=1
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
export D105_KLEG=0,0.5 CAP_ROOT=$td/d95/run LEG_PREFIX=d106_l_p
S="71 72 73 74 75 76"
V=d106_v_p1,d106_v_p2,d106_v_p3,d106_v_p4
R=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
echo "ndr $D67_NDR kleg $D105_KLEG teacher_seed_base 1060 student_pleg 0.5 student_seed_base 1065 hold $D62_HOLD rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS cap_root $CAP_ROOT" > params.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d106_* scripts/d105_stage.sh scripts/d105_expert.py scripts/d105_mix.py scripts/d67_expert.py scripts/d67_ndr.py \
    scripts/d45_expert.py scripts/d37_*.py scripts/d41_*.py scripts/leg_fault.py scripts/d62_hold.py scripts/d53_legpatch.py \
    scripts/d100_log_job.sh scripts/d100_collect_log.py scripts/d36_collect.py scripts/d54_slot_t.sh > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
mkdir -p checkpoints/students logs tlogs
echo "$(date -Iseconds) d106 starting"
# A. leg teachers
mapfile -t j < <(for s in 1 2 3 4; do echo "scripts/d106_teacher.sh $s d106_l_p$s"; done)
printf '%s\n' "${j[@]}" > teachers.txt
export D105_SEED_BASE=1060
slot "${j[@]}"
for s in 1 2 3 4; do
    t=d106_l_p${s}_028_038
    [[ -s $t/finished.txt ]] || { echo "teacher $t unfinished"; exit 1; }
    for k in "D81 PPO seed $s" "D85 PPO iterations 1000" "D105 mixture attached: P_LEG 1.0, leg K_p scale U(0.0, 0.5)" \
        "D62 post-reset hold installed" "D105 check: 0 cap rows none"; do
        grep -q "$k" $t/dr/train.*.log || { echo "check '$k' failed for $t"; exit 1; }; done
    grep -q "D105 mixture attached: P_LEG 1.0" $t/dr/record.*.log || { echo "record mixture check failed for $t"; exit 1; }
    test -s $t/dr/rl/$(cat $t/dr/rl_run.txt)/policies/policy_5998.pt || { echo "missing policy for $t"; exit 1; }
done
echo "$(date -Iseconds) finished teachers"
# Gate
gate() {  # PREFIX "SPEEDS" -> gate_PREFIX.txt
    local p=$1 l=()
    for x in "FL 26400" "RR 26600"; do read -r leg b <<< "$x"
        for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
            for k in $(seq 1 12); do sd=$((bb + k))
                l+=("scripts/d106_tlog_job.sh ${p}${leg}0_${c}_$sd 1.0 $sd $c 10 $root/d106_l_p$((1 + sd % 4))_028_038/dr $leg:0"); done
        done
    done
    printf '%s\n' "${l[@]}" > tlogs_$p.txt
    export SPEEDS="$2" LOGROOT=tlogs
    slot "${l[@]}"
    unset LOGROOT SPEEDS
    [[ $(ls tlogs/${p}*_[n0]_26???/finished.txt 2>/dev/null | wc -l) == 48 ]] || { echo "missing teacher logs $p"; return 1; }
    docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d106_gate.py /run/tlogs "$p" > gate_$p.tmp 2>&1 && mv gate_$p.tmp gate_$p.txt
}
gate t "0.9 1.2" || exit 1
echo "$(date -Iseconds) finished gate 0.9/1.2: $(grep '^GATE' gate_t.txt)"
if grep -q "^GATE s03 ok s06 ok" gate_t.txt; then sp="0.9 1.2"
elif grep -q "^GATE s03 ok s06 fail" gate_t.txt; then sp="0.6 0.9"
else
    gate u "0.3 0.6" || exit 1
    echo "$(date -Iseconds) finished gate 0.3/0.6: $(grep '^GATE' gate_u.txt)"
    if grep -q "^GATE s03 ok s06 ok" gate_u.txt; then sp="0.3 0.6"
    else
        echo "STOP: the leg teacher falls at 0.3/0.6 m/s" > report.txt
        echo "$(date -Iseconds) finished report: VERDICT GATE-STOP"; date -Iseconds > finished.txt; exit 0
    fi
fi
echo "$sp" > speeds.txt
echo "$(date -Iseconds) speeds $sp"
# B. students
export D105_PLEG=0.5 D105_SPEEDS=${sp/ /,} D105_SEED_BASE=1065
mapfile -t j < <(for s in 1 2 3 4; do echo "scripts/d106_slotjob.sh $s d106_v_p$s $S"; done)
printf '%s\n' "${j[@]}" > retrain.txt
slot "${j[@]}"
for s in 1 2 3 4; do
    t=d106_v_p${s}_028_038
    [[ -s $t/finished.txt ]] || { echo "retraining $t unfinished"; exit 1; }
    grep -q "D106 replay: cap [0-9]* windows" $t/dagger/replay/run.*.log || { echo "replay check failed for $t"; exit 1; }
    for r in 1 6; do f=$t/dagger/collect/dagger/r$r/shared
        for k in "D105 labelling speeds \[$D105_SPEEDS\]" "D105 mixture attached: P_LEG 0.5, leg K_p scale U(0.0, 0.5)" \
            "D106 per-hypothesis teachers: cap rows <- " "D106 teacher calls"; do
            grep -q "$k" $f/run.*.log || { echo "collect check '$k' failed for $t round $r"; exit 1; }; done
    done
    for u in $S; do test -s checkpoints/students/d106_v_p${s}_$u/params.pkl || { echo "missing student d106_v_p${s}_$u"; exit 1; }; done
done
(cd checkpoints/students && sha256sum d106_v_*/params.pkl) > students.sha256
echo "$(date -Iseconds) finished retraining"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
(cd checkpoints/students && sha256sum d95_k028_*/params.pkl) >> students.sha256
# Logs
export SPEEDS="$sp"
fresh=1; [[ $sp == "0.9 1.2" ]] && fresh=0
l=()
for x in "FL 26400" "RR 26600"; do read -r leg b <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for k in $(seq 1 12); do
            l+=("scripts/d100_log_job.sh v${leg}0_${c}_$((bb + k)) 1.0 $((bb + k)) $c 10 $V $leg:0")
            ((fresh)) && l+=("scripts/d100_log_job.sh r${leg}0_${c}_$((bb + k)) 1.0 $((bb + k)) $c 10 $R $leg:0")
        done
    done
done
for x in "c30 0.30 ALL:1.0 27000 6" "c43 0.43 ALL:1.0 27200 6" "none 1.0 ALL:1.0 27400 6" "A35 1.0 ALL:0.35 27600 4"; do
    read -r name a leg b n <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for k in $(seq 1 "$n"); do
            l+=("scripts/d100_log_job.sh v${name}_${c}_$((bb + k)) $a $((bb + k)) $c 10 $V $leg")
            ((fresh)) && l+=("scripts/d100_log_job.sh r${name}_${c}_$((bb + k)) $a $((bb + k)) $c 10 $R $leg")
        done
    done
done
printf '%s\n' "${l[@]}" > logs.txt
slot "${l[@]}"
[[ $(ls logs/[vr]*_[n0]_2[67]???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs"
if ((fresh)); then
    docker run --rm -v "$root:/run" -w /run simdist:latest python scripts/d106_walk.py /run/logs /run/logs /run/logs r > report.tmp 2>&1 \
        && mv report.tmp report.txt || exit 1
else
    docker run --rm -v "$root:/run" -v $td/d104/run/logs:/d104logs:ro -v $td/d105/run/logs:/d105logs:ro -w /run simdist:latest \
        python scripts/d106_walk.py /run/logs /d105logs /d104logs s /d105logs > report.tmp 2>&1 && mv report.tmp report.txt || exit 1
fi
echo "$(date -Iseconds) finished report: $(grep '^VERDICT' report.txt)"
date -Iseconds > finished.txt
