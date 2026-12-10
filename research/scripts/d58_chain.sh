#!/usr/bin/env bash
# Design 58: DAgger with 6 rounds, 4096 labels per env (x4) and 3000 fit steps per round, on the design-56 true-fault teacher
# (teacher_orc, PPO 1000 iterations, FL K_p = 0). Defaults of the shared DAgger scripts are unchanged; the D58_* options set this.
# Usage: d58_chain.sh GPU shared   (replay + shared round-1 labels from the BC student)
#        d58_chain.sh GPU SEED     (rounds 1-6 for one student seed, each round continuing the previous one)
set -euo pipefail
gpu=$1; s=$2
run=$(cd "$(dirname "$0")/.." && pwd)
ret="$run/teacher_orc"
d="$ret/dagger/scripts/d53_dagger_job.sh"
export D41_SRC=/mnt/newssd/cjkim/td/d56/run/teacher_orc/dr D41_CAP=1.0 D41_WM=go1_paper:368920
export D53_LEG=FL:0 D53_SEED=53 D53_ITERS=1000 D58_QUOTA=4096 D58_STEPS=3000
if [[ $s == shared ]]; then
    bash "$d" "$gpu" prepare replay 1 shared
    bash "$d" "$gpu" collect dagger 1 shared
    echo "$(date -Iseconds) finished shared round 1"
    exit 0
fi
for r in 1 2 3 4 5 6; do
    if ((r > 1)); then bash "$d" "$gpu" collect dagger "$r" "$s"; fi
    bash "$d" "$gpu" fit dagger "$r" "$s"
    src="$ret/dagger/checkpoints/students/d41_dagger_${s}_r$r"
    dst="$run/checkpoints/students/d58_orc_r${r}_$s"
    [[ -d $dst ]] || cp -R "$src" "$dst"
    cmp "$src/params.pkl" "$dst/params.pkl"
    echo "$(date -Iseconds) seed $s finished round $r"
done
