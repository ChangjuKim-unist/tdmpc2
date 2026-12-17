#!/usr/bin/env bash
# Design 92 driver (/mnt/newssd/cjkim/td/d92/run): the design-87 true-size teachers (U(0.31, 0.35), PPO seeds 1-3, 240 iterations) act
# alone at actual cap 0.33, conditions n and 0, 6 units each (36 tests). slot*.lock are links to the running design-91 driver's locks, so
# both drivers keep one Isaac job per GPU.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd); cd "$root"
exec 9>driver.lock; flock -n 9
export D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
sha256sum scripts/d92_* scripts/d79_* scripts/d52_eval.py scripts/d37_eval.py scripts/d66_* scripts/d54_slot.sh > sources.sha256
echo "$(date -Iseconds) design 92 starting"
mapfile -t t < <(for c in n 0; do for u in 0 1 2 3 4 5; do for s in 1 2 3; do
    echo "scripts/d92_ev_job.sh d87_teacher_p$s /mnt/newssd/cjkim/td/d87/run/d87_t_p${s}_031_035/dr 5238 $c 0.33 $u"; done; done; done)
printf '%s\n' "${t[@]}" > tests.txt
for s in 0 1 2 3; do awk -v s=$s 'NR % 4 == s' tests.txt > tests.$s; bash scripts/d92_slot.sh $s tests.$s & done
wait
echo "$(date -Iseconds) finished tests"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d87/run:/d87:ro -v /mnt/newssd/cjkim/td/d88p:/pilot:ro -w /run/scripts simdist:latest \
    python d92_report.py /run /d87 /pilot > report.txt 2>&1
date -Iseconds > finished.txt
