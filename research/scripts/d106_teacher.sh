#!/usr/bin/env bash
# Design 106: the leg teacher. Design 105's teacher pipeline (d105_stage.sh: PPO D53_ITERS iterations from model_4999, nuisance DR
# D67_NDR, design-62 hold with D62_HOLD=1, export, record, process) with D105_PLEG=1: at every reset one leg (uniform) at K_p scale
# U(D105_KLEG) with the nominal cap, so every environment is a leg fault. The cap DR of Go1DR still runs (D45_RANGE 0.28,0.38) but
# d105_mix puts the leg rows back to the nominal cap. Mixture seed D105_SEED_BASE + PPO seed. No BC fit (the student starts from
# design 95's BC student). Usage: D67_NDR=... D53_ITERS=... D105_KLEG=... D105_SEED_BASE=... d106_teacher.sh GPU PPO_SEED PREFIX
set -euo pipefail
gpu=$1; export D81_PPO_SEED=$2; prefix=$3
: "${D67_NDR:?}" "${D53_ITERS:?}" "${D105_KLEG:?}" "${D105_SEED_BASE:?}"
export D105_PLEG=1 D105_SEED=$((D105_SEED_BASE + D81_PPO_SEED)) D45_RANGE=0.28,0.38
run=$(cd "$(dirname "$0")/.." && pwd)
ret="$run/${prefix}_028_038"
if [[ -s "$ret/finished.txt" ]]; then exit 0; fi
mkdir -p "$ret/scripts"
exec 9>"$ret/driver.lock"
flock 9
echo "$D67_NDR" > "$ret/ndr.txt"
echo "iters $D53_ITERS ppo_seed $D81_PPO_SEED pleg $D105_PLEG kleg $D105_KLEG mix_seed $D105_SEED hold ${D62_HOLD:-0}" > "$ret/teacher.txt"
files=(d105_stage.sh d105_expert.py d105_mix.py leg_fault.py d62_hold.py d67_expert.py d67_ndr.py d45_expert.py d37_expert.py)
cp -n "${files[@]/#/$run/scripts/}" "$ret/scripts/"
for f in "${files[@]}"; do cmp "$run/scripts/$f" "$ret/scripts/$f"; done
for stage in train export record process; do
    bash "$ret/scripts/d105_stage.sh" "$gpu" "$stage"
    echo "$(date -Iseconds) ${prefix} finished stage $stage"
done
date -Iseconds > "$ret/finished.txt"
