#!/usr/bin/env bash
# Design 84 driver (in /mnt/newssd/cjkim/td/d84/run; scripts = design-83 run scripts + d84_* + d84e_*): seed-ensemble students
# (action average of retrained students, d84e_eval.py) tested at actual cap 0.37 in each design-80 session condition, original
# seeds (offset 0 = the design-79 seeds). No new retraining. Arms:
#   A  (primary) every candidate of the session's range: 8 members for 0.28, 0.35, 0.36 (PPO seeds 1-8, designs 81-83), 4 members
#      for 0.33, 0.34 (seeds 1-4, designs 81-82);
#   A4 seeds 1-4 only, for 0.28, 0.35, 0.36;
#   AT the three true-size students T (design 79), TA, TB (design 81), conditions n and 0.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exec 9>driver.lock
flock -n 9
TD=/mnt/newssd/cjkim/td
TEST_NUISANCE="friction=0.5,add_mass=1.5,delay=1"
echo "test $TEST_NUISANCE" > nuisance.txt
docker image inspect simdist:latest --format '{{.Id}}' > image-id.txt
cmp "$TD/d83/run/image-id.txt" image-id.txt || { echo "image differs from design 83"; exit 1; }
cp "$TD/d83/run/d80_identification.json" d80_identification.json
sha256sum scripts/d84_* scripts/d84e_* scripts/d83_report.py scripts/d81_report.py scripts/d79_* d80_identification.json > sources.sha256
slot() { printf '%s\n' "$@" | xargs -P 4 -L 1 bash scripts/d54_slot.sh; }
echo "$(date -Iseconds) design 84 starting"
mkdir -p checkpoints/students
copy() {  # copy() SRC_RUN PREFIX: students PREFIX_71..76
    for u in 71 72 73 74 75 76; do
        [[ -d checkpoints/students/$2_$u ]] || cp -R "$1/checkpoints/students/$2_$u" checkpoints/students/
        cmp "$1/checkpoints/students/$2_$u/params.pkl" "checkpoints/students/$2_$u/params.pkl" || exit 1
    done
}
s14() { echo "d81_k$1 d82_k$1_p2 d82_k$1_p3 d82_k$1_p4"; }
s58() { echo "d83_k$1_p5 d83_k$1_p6 d83_k$1_p7 d83_k$1_p8"; }
for k in 028 035 036; do for m in $(s14 $k) $(s58 $k); do copy "$TD/d83/run" $m; done; done
for k in 033 034; do for m in $(s14 $k); do copy "$TD/d82/run" $m; done; done
copy "$TD/d79/run" d79_t; copy "$TD/d81/run" d81_ta; copy "$TD/d81/run" d81_tb
(cd checkpoints/students && sha256sum */params.pkl) > students.sha256
csv() { echo "$*" | tr ' ' ','; }
declare -A M
for k in 028 035 036; do M[d84_a_k$k]=$(csv $(s14 $k) $(s58 $k)); M[d84_a4_k$k]=$(csv $(s14 $k)); done
for k in 033 034; do M[d84_a_k$k]=$(csv $(s14 $k)); done
M[d84_at]=d79_t,d81_ta,d81_tb
for n in "${!M[@]}"; do echo "$n ${M[$n]}"; done | sort > members.txt
jobs=()
add() { for u in 0 1 2 3 4 5; do jobs+=("scripts/d84_job.sh D84_MEMBERS=${M[$1]} D66_NUISANCE=$TEST_NUISANCE $1 $2 0.37 $u 0"); done; }
add d84_a_k028 n; add d84_a_k035 n; add d84_a_k036 n; add d84_a_k035 0; add d84_a_k034 0; add d84_a_k033 0
add d84_a4_k028 n; add d84_a4_k035 n; add d84_a4_k036 n; add d84_a4_k035 0
add d84_at n; add d84_at 0
printf '%s\n' "${jobs[@]}" > jobs.txt
slot "${jobs[@]}"
echo "$(date -Iseconds) finished tests"
docker run --rm -v "$root:/run" -v "$TD/d79/run:/d79:ro" -v "$TD/d80/run:/d80:ro" -v "$TD/d81/run:/d81:ro" -v "$TD/d82/run:/d82:ro" \
    -v "$TD/d83/run:/d83:ro" -w /run/scripts simdist:latest python d84_report.py /run /d79 /d80 /d81 /d82 /d83 /run/report > report.txt 2>&1
echo "$(date -Iseconds) finished report"
date -Iseconds > finished.txt
