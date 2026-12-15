#!/usr/bin/env bash
# Design 81 pilot 2 (unregistered), in /mnt/newssd/cjkim/td/d81/pilot: the 12 student sets validated at their range's lower edge
# under a nuisance that does not use the test values (the centre of the retraining nuisance DR: friction 0.7, added mass 1.0 kg,
# no delay), new seeds (offset 2000); then d81p2_analyze.py against the test and retest falls.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver2.lock
flock -n 9
export D66_NUISANCE="friction=0.7,add_mass=1.0,delay=0"
SETS="d79_t:0.35 d81_ta:0.35 d81_tb:0.35 d79_o:0.39 d79_b:0.23 d79_e:0.23 d80_c028:0.26 d80_c035:0.33 d80_c036:0.34
      d81_k028:0.28 d81_k035:0.35 d81_k036:0.36"
echo "$(date -Iseconds) pilot 2 starting"
jobs=()
for u in 0 1 2 3 4 5; do for s in $SETS; do jobs+=("scripts/d81p_ev_job.sh ${s%%:*} n ${s#*:} $u 2000"); done; done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash scripts/d54_slot.sh
echo "$(date -Iseconds) finished evaluations"
docker run --rm -v "$root:/run" -v /mnt/newssd/cjkim/td/d79/run:/d79:ro -v /mnt/newssd/cjkim/td/d80/run:/d80:ro \
    -v /mnt/newssd/cjkim/td/d81/run:/d81:ro -w /run/scripts simdist:latest python d81p2_analyze.py /run > analysis2.txt 2>&1
echo "$(date -Iseconds) finished analysis"
date -Iseconds > finished2.txt
