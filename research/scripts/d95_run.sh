#!/usr/bin/env bash
# Design 95 driver (/mnt/newssd/cjkim/td/d95/run): design-94 sessions and ranges, every teacher trained for 1000 PPO iterations.
# Stage 1: true-size references U(0.31, 0.35) (PPO seeds 1-3) and the range that failed, U(0.28, 0.38) (seeds 1-4); gate = V and the
# sessions of that range. Stage 2 (gate passed): the other five ranges. Last: the U(0.28, 0.38) teachers alone (240 and 1000 iterations).
# Usage: d95_run.sh
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
td=/mnt/newssd/cjkim/td; old=$td/d94/run
export D93_ROUNDS=6 D93_ENV_SEEDS=12 D58_STEPS=3000 D53_ITERS=1000
export D67_NDR="fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"; NUI="friction=0.5,add_mass=1.5,delay=1"
CAP=0.33 S="71 72 73 74 75 76"
echo "$D67_NDR" > ndr.txt; echo "test $NUI" > nuisance.txt
echo "cap $CAP sessions of design 94, rounds $D93_ROUNDS env_seeds $D93_ENV_SEEDS steps $D58_STEPS iters $D53_ITERS" > params.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d95_* scripts/d93_* scripts/d92_* scripts/d91_report.py scripts/d41_*.py scripts/d89_report.py scripts/d84_* scripts/d84e_* scripts/d79_* scripts/d67_* scripts/d54_slot.sh scripts/d45_expert.py scripts/d37_*.py > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
mkdir -p checkpoints/students logs
cp -n "$old/identification.json" identification.json; cp -n "$old/ranges.txt" ranges_d94.txt
sha256sum identification.json ranges_d94.txt >> sources.sha256
for u in 0 1 2 3 4 5; do mkdir -p eval/$CAP/$u; for x in "$old"/eval/$CAP/$u/*_ens*_s0; do [[ -d eval/$CAP/$u/$(basename "$x") ]] || cp -r "$x" eval/$CAP/$u/; done; done
pre() { python3 -c "print(f'd95_k{round($1 * 100):03d}')"; }
tag() { python3 -c "print(f'{round($1 * 100):03d}_{round($2 * 100):03d}')"; }
hi() { python3 -c "print(f'{$1 + 0.10:.2f}')"; }
train() { echo "scripts/d93_slotjob.sh none $2 $1 $(hi $1) $(pre $1)_p$2 $S"; }  # LO PPO_SEED
tests() { for u in 0 1 2 3 4 5; do echo "scripts/d84_job.sh D84_MEMBERS=$1 D66_NUISANCE=$NUI $2 $3 $CAP $u 0"; done; }  # MEMBERS NAME COND
m4() { echo "$1_p1,$1_p2,$1_p3,$1_p4"; }
check() {  # PREFIX_p SEED TAG
    grep -q "D81 PPO seed $2" $1_$3/dr/train.*.log && ls $1_$3/dr/rl/*/model_5998.pt > /dev/null || { echo "PPO check failed for $1"; return 1; }
    for u in $S; do test -s "checkpoints/students/$1_$u/params.pkl" || { echo "missing student $1_$u"; return 1; }; done; }
report() { docker run --rm -v "$root:/run" -w /run/scripts simdist:latest python d95_report.py /run /run/report "$1"; }
teachers() {
    export D66_NUISANCE="$NUI"
    local t; mapfile -t t < <(for u in 0 1 2 3 4 5; do for s in 1 2 3 4; do
        echo "scripts/d92_ev_job.sh d93_teacher_p$s $td/d93/run/d93_k028_p${s}_028_038/dr 5238 n $CAP $u"
        echo "scripts/d92_ev_job.sh d95_teacher_p$s $root/d95_k028_p${s}_028_038/dr 5998 n $CAP $u"; done; done)
    slot "${t[@]}"; printf '%s\n' "${t[@]}" >> tests.txt; }
echo "$(date -Iseconds) d95 starting"
mapfile -t j < <(for s in 1 2 3 4; do train 0.28 $s; ((s < 4)) && echo "scripts/d93_slotjob.sh none $s 0.31 0.35 d95_t_p$s $S"; done; train 0.29 1)
printf '%s\n' "${j[@]}" > retrain.txt
slot "${j[@]}"
echo "$(date -Iseconds) finished stage 1 retraining"
for s in 1 2 3; do check d95_t_p$s $s 031_035 || exit 1; done
for s in 1 2 3 4; do check d95_k028_p$s $s 028_038 || exit 1; done
mapfile -t t < <(for c in n 0; do tests d95_t_p1,d95_t_p2,d95_t_p3 d95_t_ens3 $c; tests "$(m4 d95_k028)" d95_k028_ens $c; done)
printf '%s\n' "${t[@]}" > tests.txt
slot "${t[@]}"
echo "$(date -Iseconds) finished stage 1 tests"
report gate > gate.txt 2>&1
if ! grep -q GATE_PASS gate.txt; then
    echo "$(date -Iseconds) gate failed or errored"; teachers; report gate > report.txt 2>&1; date -Iseconds > finished.txt; exit 0; fi
echo "$(date -Iseconds) gate passed"
mapfile -t los < <(awk '$1 != "0.28" {print $1}' ranges_d94.txt)
mapfile -t j < <(for s in 1 2 3 4; do for lo in "${los[@]}"; do train $lo $s; done; done)
printf '%s\n' "${j[@]}" >> retrain.txt
slot "${j[@]}"
echo "$(date -Iseconds) finished stage 2 retraining"
for lo in "${los[@]}"; do for s in 1 2 3 4; do check $(pre $lo)_p$s $s $(tag $lo $(hi $lo)) || exit 1; done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
mapfile -t t < <(python3 - <<'PY'
import json
for lo, c in sorted({(s["lo"], s["cond"]) for s in json.load(open("identification.json")).values() if s["lo"] != 0.28}):
    print(f"{lo:.2f} {c}")
PY
)
mapfile -t t < <(for x in "${t[@]}"; do set -- $x; tests "$(m4 $(pre $1))" $(pre $1)_ens $2; done)
printf '%s\n' "${t[@]}" >> tests.txt
slot "${t[@]}"
echo "$(date -Iseconds) finished stage 2 tests"
report full > report.txt 2>&1
echo "$(date -Iseconds) finished verdict report; teachers next"
teachers
report full > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
