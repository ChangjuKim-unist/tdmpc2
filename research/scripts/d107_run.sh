#!/usr/bin/env bash
# Design 107 driver (gpu1 /mnt/newssd/cjkim/td/d107/run): per-leg paralysis teachers, then per-hypothesis distillation.
# A. Leg teachers (d107_teacher.sh): for each leg FR, FL, RR, RL and PPO seed 1-4, PPO 1000 iterations from model_4999 with every
#    reset that leg at K_p 0 (nominal cap, K_d fixed), nuisance DR as design 95, design-62 hold; export, record, process. 16 teachers.
# Gate. The matching leg teacher (d107_l_LEG_p(1 + SEED % 4)) walks identification logs with design 37's start variation
#    (d107_tlog_job.sh) with FL/RR K_p 0, nuisance n/0, seeds 26401-26712 (12 distinct trials per cell), at 0.9/1.2 m/s
#    (d106_gate.py). Both slots <= 0.25 walking falls per log in every cell: speeds 0.9/1.2. Only the 0.9 slot: 0.6/0.9. The 0.9 slot
#    fails: the same logs at 0.3/0.6; both slots pass: 0.3/0.6, else stop (no stage B).
# B. Students V (d107_slotjob.sh -> d107_retrain.sh): design 95's BC student and cap teacher S, replay = cap + 1/4 of each leg
#    recording, 6 pooled DAgger rounds (12 starts per speed, 3000 fit steps, students 71-76) on the mixture (P_LEG 1/2, one leg
#    uniform at K_p 0) at the gate's speeds; cap rows labelled by design 95's teacher S, leg rows by the teacher of that leg (seed S).
# Logs (gate speeds, 10 s each, start variation, d107_log_job.sh): V and R on FL/RR K_p 0 (26401-26712), c30, c43, none (27001-27506,
#    6 per condition) and A35 (27601-27704, 4, recorded only), paired seeds. Report: d106_walk.py (V1-V3).
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D53_ITERS=1000 D62_HOLD=1
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
export CAP_ROOT=$td/d95/run LEG_PREFIX=d107_l_
S="71 72 73 74 75 76"
V=d107_v_p1,d107_v_p2,d107_v_p3,d107_v_p4
R=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
echo "ndr $D67_NDR teacher_kleg 0,0 teacher_seed_base 1070 student_pleg 0.5 student_kleg 0,0 student_seed_base 1075 vary 1 hold $D62_HOLD rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS cap_root $CAP_ROOT" > params.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d107_* scripts/d106_replay.py scripts/d106_gate.py scripts/d106_walk.py scripts/d106_teacher_log.py scripts/d106_tlog_job.sh scripts/d105_stage.sh scripts/d105_expert.py scripts/d105_mix.py scripts/d67_expert.py scripts/d67_ndr.py \
    scripts/d45_expert.py scripts/d37_*.py scripts/d41_*.py scripts/leg_fault.py scripts/d62_hold.py scripts/d53_legpatch.py \
    scripts/d107_log_job.sh scripts/d100_collect_log.py scripts/d36_collect.py scripts/d54_slot_t.sh > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
mkdir -p checkpoints/students logs tlogs
echo "$(date -Iseconds) d107 starting"
# A. leg teachers
mapfile -t j < <(for s in 1 2 3 4; do for g in FR FL RR RL; do echo "scripts/d107_teacher.sh $s $g d107_l_${g}_p$s"; done; done)
printf '%s\n' "${j[@]}" > teachers.txt
export D105_SEED_BASE=1070
slot "${j[@]}"
for s in 1 2 3 4; do for g in FR FL RR RL; do
    t=d107_l_${g}_p${s}_028_038
    [[ -s $t/finished.txt ]] || { echo "teacher $t unfinished"; exit 1; }
    for k in "D81 PPO seed $s" "D85 PPO iterations 1000" "D105 mixture attached: P_LEG 1.0, leg K_p scale U(0.0, 0.0)" \
        "D105 legs \['$g'\]" "D62 post-reset hold installed" "D105 check: 0 cap rows none"; do
        grep -q "$k" $t/dr/train.*.log || { echo "check '$k' failed for $t"; exit 1; }; done
    grep -q "D105 legs \['$g'\]" $t/dr/record.*.log || { echo "record leg check failed for $t"; exit 1; }
    test -s $t/dr/rl/$(cat $t/dr/rl_run.txt)/policies/policy_5998.pt || { echo "missing policy for $t"; exit 1; }
done; done
echo "$(date -Iseconds) finished teachers"
# Gate
gate() {  # PREFIX "SPEEDS" -> gate_PREFIX.txt
    local p=$1 l=()
    for x in "FL 26400" "RR 26600"; do read -r leg b <<< "$x"
        for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
            for k in $(seq 1 12); do sd=$((bb + k))
                l+=("scripts/d107_tlog_job.sh ${p}${leg}0_${c}_$sd 1.0 $sd $c 10 $root/d107_l_${leg}_p$((1 + sd % 4))_028_038/dr $leg:0"); done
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
grep -q "D107 start variation installed (seed 26401)" tlogs/tFL0_n_26401/s03/run.log || { echo "start variation check failed (gate)"; exit 1; }
echo "$(date -Iseconds) finished gate 0.9/1.2: $(grep '^GATE' gate_t.txt)"
if grep -q "^GATE s03 ok s06 ok" gate_t.txt; then sp="0.9 1.2"
elif grep -q "^GATE s03 ok s06 fail" gate_t.txt; then sp="0.6 0.9"
else
    gate u "0.3 0.6" || exit 1
    echo "$(date -Iseconds) finished gate 0.3/0.6: $(grep '^GATE' gate_u.txt)"
    if grep -q "^GATE s03 ok s06 ok" gate_u.txt; then sp="0.3 0.6"
    else
        echo "STOP: the per-leg teachers fall at 0.3/0.6 m/s" > report.txt
        echo "$(date -Iseconds) finished report: VERDICT GATE-STOP"; date -Iseconds > finished.txt; exit 0
    fi
fi
echo "$sp" > speeds.txt
echo "$(date -Iseconds) speeds $sp"
# B. students
export D105_PLEG=0.5 D105_KLEG=0,0 D105_SPEEDS=${sp/ /,} D105_SEED_BASE=1075
mapfile -t j < <(for s in 1 2 3 4; do echo "scripts/d107_slotjob.sh $s d107_v_p$s $S"; done)
printf '%s\n' "${j[@]}" > retrain.txt
slot "${j[@]}"
for s in 1 2 3 4; do
    t=d107_v_p${s}_028_038
    [[ -s $t/finished.txt ]] || { echo "retraining $t unfinished"; exit 1; }
    grep -q "D107 replay: cap [0-9]* windows" $t/dagger/replay/run.*.log || { echo "replay check failed for $t"; exit 1; }
    for r in 1 6; do f=$t/dagger/collect/dagger/r$r/shared
        for k in "D105 labelling speeds \[$D105_SPEEDS\]" "D105 mixture attached: P_LEG 0.5, leg K_p scale U(0.0, 0.0)" \
            "D107 per-leg teachers: cap rows <- " "D107 teacher calls"; do
            grep -q "$k" $f/run.*.log || { echo "collect check '$k' failed for $t round $r"; exit 1; }; done
    done
    for u in $S; do test -s checkpoints/students/d107_v_p${s}_$u/params.pkl || { echo "missing student d107_v_p${s}_$u"; exit 1; }; done
done
(cd checkpoints/students && sha256sum d107_v_*/params.pkl) > students.sha256
echo "$(date -Iseconds) finished retraining"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
(cd checkpoints/students && sha256sum d95_k028_*/params.pkl) >> students.sha256
# Logs
export SPEEDS="$sp"
fresh=1  # start variation: R walks every seed again (design 104/105 logs had no variation)
l=()
for x in "FL 26400" "RR 26600"; do read -r leg b <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for k in $(seq 1 12); do
            l+=("scripts/d107_log_job.sh v${leg}0_${c}_$((bb + k)) 1.0 $((bb + k)) $c 10 $V $leg:0")
            ((fresh)) && l+=("scripts/d107_log_job.sh r${leg}0_${c}_$((bb + k)) 1.0 $((bb + k)) $c 10 $R $leg:0")
        done
    done
done
for x in "c30 0.30 ALL:1.0 27000 6" "c43 0.43 ALL:1.0 27200 6" "none 1.0 ALL:1.0 27400 6" "A35 1.0 ALL:0.35 27600 4"; do
    read -r name a leg b n <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for k in $(seq 1 "$n"); do
            l+=("scripts/d107_log_job.sh v${name}_${c}_$((bb + k)) $a $((bb + k)) $c 10 $V $leg")
            ((fresh)) && l+=("scripts/d107_log_job.sh r${name}_${c}_$((bb + k)) $a $((bb + k)) $c 10 $R $leg")
        done
    done
done
printf '%s\n' "${l[@]}" > logs.txt
slot "${l[@]}"
[[ $(ls logs/[vr]*_[n0]_2[67]???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
grep -q "D107 start variation installed (seed 26401)" logs/vFL0_n_26401/s03/run.log || { echo "start variation check failed (logs)"; exit 1; }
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
