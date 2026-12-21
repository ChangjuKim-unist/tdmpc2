#!/usr/bin/env bash
# Design 105 driver (gpu1 /mnt/newssd/cjkim/td/d105/run): the identification walker W trained over the hypothesis mixture.
# 1. Four PPO teachers (seeds 1-4, 1000 iterations from model_4999): cap U(0.28, 0.38) with nominal gains or, with probability 1/2 per
#    reset, one leg (uniform) at K_p scale U(0, 0.5) with the nominal cap (d105_mix); nuisance DR as design 95; design-62 hold.
#    Distillation as design 95 (6 DAgger rounds, 12 starts per speed, 3000 fit steps, students 71-76) with the same mixture in the
#    labelling simulator and labels at the identification speeds 0.9/1.2 m/s. Students d105_w_pS_7U.
# 2. Logs (0.9/1.2 m/s, 10 s each, as design 102): W with FL/RR K_p 0 on the design-104 student seeds (26401-26712; R = those
#    design-104 logs), and W and R (d95_k028 ensemble) on cap 0.30, cap 0.43, no fault (6 per condition) and every-joint K_p 0.35
#    (4 per condition, recorded only), seeds 27001-27704.
# 3. d105_walk.py: W1-W3.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td
export D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D53_ITERS=1000 D62_HOLD=1
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"
export D105_PLEG=0.5 D105_KLEG=0,0.5 D105_SPEEDS=0.9,1.2 D105_SEED_BASE=1050
S="71 72 73 74 75 76"
W=d105_w_p1,d105_w_p2,d105_w_p3,d105_w_p4
R=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
echo "ndr $D67_NDR pleg $D105_PLEG kleg $D105_KLEG speeds $D105_SPEEDS seed_base $D105_SEED_BASE hold $D62_HOLD rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS" > params.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d105_* scripts/d67_expert.py scripts/d67_ndr.py scripts/d45_expert.py scripts/d37_*.py scripts/d41_*.py scripts/leg_fault.py \
    scripts/d62_hold.py scripts/d53_legpatch.py scripts/d100_log_job.sh scripts/d100_collect_log.py scripts/d54_slot_t.sh > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot_t.sh; }
cpst() { for u in $S; do [[ -s checkpoints/students/$2_$u/params.pkl ]] || { mkdir -p checkpoints/students/$2_$u && cp -r "$td/$1/run/checkpoints/students/$2_$u/." checkpoints/students/$2_$u/; }; done; }
mkdir -p checkpoints/students logs
echo "$(date -Iseconds) d105 starting"
mapfile -t j < <(for s in 1 2 3 4; do echo "scripts/d105_slotjob.sh none $s 0.28 0.38 d105_w_p$s $S"; done)
printf '%s\n' "${j[@]}" > retrain.txt
slot "${j[@]}"
for s in 1 2 3 4; do
    t=d105_w_p${s}_028_038
    [[ -s $t/finished.txt ]] || { echo "retraining $t unfinished"; exit 1; }
    for k in "D81 PPO seed $s" "D85 PPO iterations 1000" "D105 mixture attached: P_LEG 0.5, leg K_p scale U(0.0, 0.5)" "D62 post-reset hold installed"; do
        grep -q "$k" $t/dr/train.*.log || { echo "check '$k' failed for $t"; exit 1; }; done
    grep -q "D105 mixture attached" $t/dr/record.*.log || { echo "record mixture check failed for $t"; exit 1; }
    for r in 1 6; do grep -q "D105 labelling speeds \[0.9,1.2\]" $t/dagger/collect/dagger/r$r/shared/run.*.log && \
        grep -q "D105 mixture attached" $t/dagger/collect/dagger/r$r/shared/run.*.log || { echo "collect check failed for $t round $r"; exit 1; }; done
    for u in $S; do test -s checkpoints/students/d105_w_p${s}_$u/params.pkl || { echo "missing student d105_w_p${s}_$u"; exit 1; }; done
done
(cd checkpoints/students && sha256sum d105_w_*/params.pkl) > students.sha256
echo "$(date -Iseconds) finished retraining"
for s in 1 2 3 4; do cpst d95 d95_k028_p$s; done
(cd checkpoints/students && sha256sum d95_k028_*/params.pkl) >> students.sha256
export SPEEDS="0.9 1.2"
l=()
for x in "FL 26400" "RR 26600"; do read -r leg b <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for k in $(seq 1 12); do l+=("scripts/d100_log_job.sh w${leg}0_${c}_$((bb + k)) 1.0 $((bb + k)) $c 10 $W $leg:0"); done
    done
done
for x in "c30 0.30 ALL:1.0 27000 6" "c43 0.43 ALL:1.0 27200 6" "none 1.0 ALL:1.0 27400 6" "A35 1.0 ALL:0.35 27600 4"; do
    read -r name a leg b n <<< "$x"
    for c in n 0; do bb=$b; [[ $c == n ]] || bb=$((b + 100))
        for k in $(seq 1 "$n"); do
            l+=("scripts/d100_log_job.sh w${name}_${c}_$((bb + k)) $a $((bb + k)) $c 10 $W $leg")
            l+=("scripts/d100_log_job.sh r${name}_${c}_$((bb + k)) $a $((bb + k)) $c 10 $R $leg")
        done
    done
done
printf '%s\n' "${l[@]}" > logs.txt
slot "${l[@]}"
[[ $(ls logs/[wr]*_[n0]_2[67]???/finished.txt 2>/dev/null | wc -l) == ${#l[@]} ]] || { echo "missing logs"; exit 1; }
echo "$(date -Iseconds) finished logs"
docker run --rm -v "$root:/run" -v $td/d104/run/logs:/d104logs:ro -w /run simdist:latest \
    python scripts/d105_walk.py /run/logs /d104logs > report.tmp 2>&1 && mv report.tmp report.txt || exit 1
echo "$(date -Iseconds) finished report: $(grep '^VERDICT' report.txt)"
date -Iseconds > finished.txt
