#!/usr/bin/env bash
# Design 93 driver (/mnt/newssd/cjkim/td/<root>/run): end-to-end at true cap 0.33 with the longer distillation (d93_retrain.sh).
# Ranges come from the design-90 short logs of the design-87 sessions: U(lo, lo + 0.10), lo = c - 0.02 (RANGES below).
# (1) true-size references U(0.31, 0.35), PPO seeds 1-3 (teachers of design 87 reused when D53_ITERS is 240), and one range job;
# (2) reference ensemble (n, 0) and single references (n) at cap 0.33, gate V; (3) ranges x PPO seeds 1-4; (4) range ensembles.
# Usage: PFX=d93 D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D53_ITERS=240 d93_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
: "${PFX:?}" "${D93_ROUNDS:?}" "${D93_ENV_SEEDS:?}" "${D58_STEPS:?}" "${D53_ITERS:?}"
export D93_ROUNDS D93_ENV_SEEDS D58_STEPS D53_ITERS
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5" D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
RN="0.32 0.22 0.31"; R0="0.29 0.28"; CAP=0.33
echo "$D67_NDR" > ndr.txt; echo "test $D66_NUISANCE" > nuisance.txt
echo "rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS prefix $PFX cap $CAP ranges_n $RN ranges_0 $R0" > params.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d93_* scripts/d92_slot.sh scripts/d91_report.py scripts/d41_*.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d67_* scripts/d54_slot.sh scripts/d45_expert.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
# phases before the gate wait in line for a fixed slot (d92_slot.sh), so that a pool sharing the locks cannot starve them
queue() { printf '%s\n' "$@" > queue.txt; for q in 0 1 2 3; do awk -v s=$q 'NR % 4 == s' queue.txt > queue.$q; bash scripts/d92_slot.sh $q queue.$q & done; wait; }
S="71 72 73 74 75 76"
mkdir -p checkpoints/students logs
pre() { python3 -c "print(f'${PFX}_k{round($1 * 100):03d}')"; }
hi() { python3 -c "print(f'{$1 + 0.10:.2f}')"; }
tests() { for u in 0 1 2 3 4 5; do echo "scripts/d84_job.sh D84_MEMBERS=$1 D66_NUISANCE=$D66_NUISANCE $2 $3 $CAP $u 0"; done; }
check() {  # PREFIX_p SEED TAG
    if [[ -d $1_$3/dr ]]; then grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log || { echo "PPO seed check failed for $1"; return 1; }; fi
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
echo "$(date -Iseconds) $PFX starting"
jobs=()
for s in 1 2 3; do
    from=none; [[ $D53_ITERS == 240 ]] && from=/mnt/newssd/cjkim/td/d87/run/d87_t_p${s}_031_035
    jobs+=("scripts/d93_slotjob.sh $from $s 0.31 0.35 ${PFX}_t_p$s $S"); done
jobs+=("scripts/d93_slotjob.sh none 1 0.31 0.41 $(pre 0.31)_p1 $S")
printf '%s\n' "${jobs[@]}" > phase1.txt
queue "${jobs[@]}"
echo "$(date -Iseconds) finished reference retraining"
for s in 1 2 3; do check ${PFX}_t_p$s $s 031_035 || exit 1; done
mapfile -t t < <(for c in n 0; do tests ${PFX}_t_p1,${PFX}_t_p2,${PFX}_t_p3 ${PFX}_t_ens3 $c; done
    for s in 1 2 3; do for u in 0 1 2 3 4 5; do echo "scripts/d79_ev_job.sh ${PFX}_t_p$s n $CAP $u"; done; done)
queue "${t[@]}"
echo "$(date -Iseconds) finished reference tests"
rep() { docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d87/run:/d87:ro -v /mnt/newssd/cjkim/td/d88p:/pilot:ro -w /run/scripts simdist:latest python d93_report.py /run "$PFX" /run/report "$@"; }
rep gate > gate.txt 2>&1
if ! grep -q GATE_PASS gate.txt; then
    echo "$(date -Iseconds) gate V failed or errored; stopping (gate.txt)"; cp gate.txt report.txt; date -Iseconds > finished.txt; exit 0; fi
echo "$(date -Iseconds) gate V passed"
jobs=()
for s in 1 2 3 4; do for lo in $RN $R0; do jobs+=("scripts/d93_slotjob.sh none $s $lo $(hi $lo) $(pre $lo)_p$s $S"); done; done
printf '%s\n' "${jobs[@]}" > retrain.txt
slot "${jobs[@]}"
echo "$(date -Iseconds) finished retraining"
for lo in $RN $R0; do tag=$(python3 -c "print(f'{round($lo * 100):03d}_{round($lo * 100) + 10:03d}')"); for s in 1 2 3 4; do check $(pre $lo)_p$s $s $tag || exit 1; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
m4() { p=$(pre $1); echo "${p}_p1,${p}_p2,${p}_p3,${p}_p4"; }
mapfile -t t2 < <(for lo in $RN; do tests "$(m4 $lo)" $(pre $lo)_ens n; done; for lo in $R0; do tests "$(m4 $lo)" $(pre $lo)_ens 0; done)
slot "${t2[@]}"
printf '%s\n' "${t[@]}" "${t2[@]}" > tests.txt
echo "$(date -Iseconds) finished tests"
rep full > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
