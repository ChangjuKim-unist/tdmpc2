#!/usr/bin/env bash
# Unregistered pilot after design 88: true-size 3-student ensembles (d86_t/d87_t/d88_t, PPO seeds 1-3) at 0.31, 0.33, 0.35 (n and 0)
set -uo pipefail
cd /mnt/newssd/cjkim/td/d88p
jobs=()
for x in "0.31 d86_t" "0.33 d87_t" "0.35 d88_t"; do set -- $x; for c in n 0; do for u in 0 1 2 3 4 5; do
  jobs+=("scripts/d84_job.sh D84_MEMBERS=$2_p1,$2_p2,$2_p3 D66_NUISANCE=friction=0.5,add_mass=1.5,delay=1 ${2}_ens3 $c $1 $u 0"); done; done; done
printf "%s\n" "${jobs[@]}" > jobs.txt
printf "%s\n" "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh
date -Iseconds > finished.txt
