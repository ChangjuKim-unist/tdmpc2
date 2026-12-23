#!/usr/bin/env bash
# Design 118: continue the design-107 per-leg paralysis teacher of LEG (D118_FROM_ROOT/d107_l_LEG_{D118_FROM_P:-p1}_028_038/dr) with
# every reset a fault of LEG at K_p 0 (as design 107) and a share D118_SHARE of the resets started from the student leg-paralysis
# states of the bank D118_BANK_DIR/bank_LEG.npz (d118_bank.py, d118_reset.py). D118_FROM / D118_BANK, when set, override the two paths.
# Stages train and export of d118_stage.sh (PPO D53_ITERS iterations from the teacher's last checkpoint D118_START, nuisance DR
# D67_NDR, design-62 hold for the other resets). Mixture seed D105_SEED_BASE + PPO seed.
# Design 120 options (defaults = design 118): D118_FROM_PREFIX (default d107_l; design 120 continues d118_l), D118_SEED_BASE (bank
# seed base, default 118000).
# Usage: D67_NDR=... D53_ITERS=... D105_SEED_BASE=... D118_FROM_ROOT=... D118_BANK_DIR=... d118_teacher.sh GPU PPO_SEED LEG PREFIX
#        (folder ROOT/PREFIX_028_038)
set -euo pipefail
gpu=$1; export D81_PPO_SEED=$2; leg=$3; prefix=$4
: "${D67_NDR:?}" "${D53_ITERS:?}" "${D105_SEED_BASE:?}"
case "$leg" in FR|FL|RR|RL) ;; *) echo "bad leg $leg" >&2; exit 2;; esac
export D118_FROM=${D118_FROM:-${D118_FROM_ROOT:?}/${D118_FROM_PREFIX:-d107_l}_${leg}_${D118_FROM_P:-p1}_028_038/dr}
export D118_BANK=${D118_BANK:-${D118_BANK_DIR:?}/bank_$leg.npz}
test -s "$D118_BANK" && test -s "$D118_FROM/rl_run.txt" || { echo "missing bank or teacher for $leg" >&2; exit 1; }
export D105_PLEG=1 D105_LEGS=$leg D105_KLEG=0,0 D105_SEED=$((D105_SEED_BASE + D81_PPO_SEED)) D45_RANGE=0.28,0.38 D62_HOLD=${D62_HOLD:-1}
export D118_SEED=$((${D118_SEED_BASE:-118000} + D81_PPO_SEED))
run=$(cd "$(dirname "$0")/.." && pwd)
ret="$run/${prefix}_028_038"
if [[ -s "$ret/finished.txt" ]]; then exit 0; fi
mkdir -p "$ret/scripts"
exec 9>"$ret/driver.lock"
flock 9
echo "$D67_NDR" > "$ret/ndr.txt"
echo "iters $D53_ITERS ppo_seed $D81_PPO_SEED leg $leg pleg $D105_PLEG kleg $D105_KLEG mix_seed $D105_SEED hold $D62_HOLD from $D118_FROM start ${D118_START:-5998} bank $D118_BANK share ${D118_SHARE:-0.5} bank_seed $D118_SEED" > "$ret/teacher.txt"
files=(d118_stage.sh d118_expert.py d118_reset.py d105_expert.py d105_mix.py leg_fault.py d62_hold.py d67_expert.py d67_ndr.py d45_expert.py d37_expert.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/scripts/$f"; done
for stage in train export; do
    bash "$ret/scripts/d118_stage.sh" "$gpu" "$stage"
    echo "$(date -Iseconds) ${prefix} finished stage $stage"
done
date -Iseconds > "$ret/finished.txt"
