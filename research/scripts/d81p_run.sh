#!/usr/bin/env bash
# Design 81 pilot (unregistered), in /mnt/newssd/cjkim/td/d81/pilot: under the design-66 nuisances, 12 nuisance-DR student sets
# (designs 79-81) (a) re-tested at actual cap 0.37 with new physics and planner seeds (offset 1000) and (b) validated at their own
# retraining range's lower edge (no knowledge of the true cap) with the same new seeds; then d81p_analyze.py.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
export D66_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
SETS="d79_t:0.35:d79 d81_ta:0.35:d81 d81_tb:0.35:d81 d79_o:0.39:d79 d79_b:0.23:d79 d79_e:0.23:d79 d80_c028:0.26:d80
      d80_c035:0.33:d80 d80_c036:0.34:d80 d81_k028:0.28:d81 d81_k035:0.35:d81 d81_k036:0.36:d81"
mkdir -p checkpoints/students
for s in $SETS; do IFS=: read -r p lo d <<< "$s"; for u in 71 72 73 74 75 76; do
    [[ -d checkpoints/students/${p}_$u ]] || cp -R "/mnt/newssd/cjkim/td/$d/run/checkpoints/students/${p}_$u" checkpoints/students/
done; done
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
echo "$(date -Iseconds) pilot starting"
jobs=()
for u in 0 1 2 3 4 5; do for s in $SETS; do IFS=: read -r p lo d <<< "$s"
    jobs+=("scripts/d81p_ev_job.sh $p n 0.37 $u 1000" "scripts/d81p_ev_job.sh $p n $lo $u 1000")
done; done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh
echo "$(date -Iseconds) finished evaluations"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d79/run:/d79:ro -v /mnt/newssd/cjkim/td/d80/run:/d80:ro \
    -v /mnt/newssd/cjkim/td/d81/run:/d81:ro -w /run/scripts simdist:latest python d81p_analyze.py /run > analysis.txt 2>&1
echo "$(date -Iseconds) finished analysis"
date -Iseconds > finished.txt
