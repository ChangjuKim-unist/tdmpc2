#!/usr/bin/env bash
# Design 107: a per-leg paralysis teacher. d106_teacher.sh (design 105's teacher pipeline: PPO D53_ITERS iterations from model_4999,
# nuisance DR D67_NDR, design-62 hold with D62_HOLD=1, export, record, process) with every reset a fault of the one leg LEG at K_p 0
# (D105_PLEG=1, D105_LEGS=LEG, D105_KLEG=0,0; K_d and the cap nominal). Mixture seed D105_SEED_BASE + PPO seed.
# Usage: D67_NDR=... D53_ITERS=... D105_SEED_BASE=... d107_teacher.sh GPU PPO_SEED LEG PREFIX   (folder ROOT/PREFIX_028_038)
set -euo pipefail
gpu=$1; export D81_PPO_SEED=$2; leg=$3; prefix=$4
: "${D67_NDR:?}" "${D53_ITERS:?}" "${D105_SEED_BASE:?}"
case "$leg" in FR|FL|RR|RL) ;; *) echo "bad leg $leg" >&2; exit 2;; esac
export D105_PLEG=1 D105_LEGS=$leg D105_KLEG=0,0 D105_SEED=$((D105_SEED_BASE + D81_PPO_SEED)) D45_RANGE=0.28,0.38
run=$(cd "$(dirname "$0")/.." && pwd)
ret="$run/${prefix}_028_038"
if [[ -s "$ret/finished.txt" ]]; then exit 0; fi
mkdir -p "$ret/scripts"
exec 9>"$ret/driver.lock"
flock 9
echo "$D67_NDR" > "$ret/ndr.txt"
echo "iters $D53_ITERS ppo_seed $D81_PPO_SEED leg $leg pleg $D105_PLEG kleg $D105_KLEG mix_seed $D105_SEED hold ${D62_HOLD:-0}" > "$ret/teacher.txt"
files=(d105_stage.sh d105_expert.py d105_mix.py leg_fault.py d62_hold.py d67_expert.py d67_ndr.py d45_expert.py d37_expert.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/scripts/$f"; done
for stage in train export record process; do
    bash "$ret/scripts/d105_stage.sh" "$gpu" "$stage"
    echo "$(date -Iseconds) ${prefix} finished stage $stage"
done
date -Iseconds > "$ret/finished.txt"
