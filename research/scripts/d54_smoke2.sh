#!/usr/bin/env bash
# Design 142 scheduling smoke test for D54_PER_GPU=2 (user decision 2026-12-29; outputs to td/chk140/smoke54, scratch): on one GPU (G, taken through the shared slot lock like any job), each job type the
# next design uses runs alone, then two at once (the first of the pair = the same job as the single run, into a second root). Memory of
# the GPU is polled every second. D54_SMOKE_PHASES picks phases (default single pair-log pair-ev mixed). Outputs: mem.log, times.txt, compare.txt. Usage: d54_smoke2.sh G
set -uo pipefail
G=${1:-3}
td=/mnt/newssd/cjkim/td; S=$td/chk140/smoke54; src=$td/d141/c_t1
NUI="friction=0.68,add_mass=-0.1,delay=1"
export D54_LOCKDIR=$td/d107/run D134_NUI_N=$NUI D140_NUI=$NUI SPEEDS="0.9 1.2"
W=d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4
M=d119_k099_p1,d119_k099_p2,d119_k099_p3,d119_k099_p4
T=$td/d120/run/d120_l_FR_p1_028_038/dr
for r in A B C; do
    mkdir -p $S/$r/checkpoints/students $S/$r/logs $S/$r/eval
    [[ -d $S/$r/scripts ]] || cp -r ~/tdmpc2/research/scripts $S/$r/
    for d in $src/checkpoints/students/d95_k028_p?_7? $src/checkpoints/students/d119_k099_p?_7?; do
        [[ -e $S/$r/checkpoints/students/$(basename $d) ]] || cp -rl $d $S/$r/checkpoints/students/ 2> /dev/null || cp -r $d $S/$r/checkpoints/students/
    done
done
exec {lk}>"$D54_LOCKDIR/slot$G.lock"
echo "$(date -Iseconds) waiting for slot $G" >> $S/times.txt
flock $lk
echo "$(date -Iseconds) holding slot $G" >> $S/times.txt
# refuse if anyone else is on the GPU
for i in $(seq 1 12); do used=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); ((used <= 600)) && break; sleep 10; done
((used <= 600)) || { echo "GPU $G busy ($used MiB)" >> $S/times.txt; exit 1; }
( while true; do echo "$(date +%s.%N | cut -c1-14) $(nvidia-smi -i $G --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')"; sleep 1; done ) > $S/mem.log &
poller=$!
job() {  # ROOT TAG CMD...
    local r=$1 tag=$2; shift 2
    local t0=$(date +%s)
    (cd $S/$r && "$@") > $S/$r/$tag.out 2>&1
    local st=$?
    echo "$tag $r status $st start $t0 end $(date +%s) wall $(( $(date +%s) - t0 ))" >> $S/times.txt
}
L1=(bash scripts/d107_log_job.sh $G none100_n_194011 1.0 194011 n 10 $W ALL:1.0)
L2=(bash scripts/d107_log_job.sh $G none100_n_194012 1.0 194012 n 10 $W ALL:1.0)
E1=(bash scripts/d140_ev_job.sh $G s none-d119_k099_ens $M n 1.00 - 0 141000)
E2=(bash scripts/d140_ev_job.sh $G s none-d119_k099_ens $M n 1.00 - 1 141000)
T1=(bash scripts/d140_ev_job.sh $G t legFR0-teacher_FR $T n 1.00 FR:0 0 141000)
T2=(bash scripts/d140_ev_job.sh $G t legFR0-teacher_FR $T n 1.00 FR:0 1 141000)
P=${D54_SMOKE_PHASES:-"single pair-log pair-ev mixed"}
pair() { "$@"; }
if [[ " $P " == *" single "* ]]; then
    echo "$(date +%s) phase single" >> $S/times.txt
    D129_RESTAND=1 job A log1 "${L1[@]}"
    job A ev1 "${E1[@]}"
    job A t1 "${T1[@]}"
fi
if [[ " $P " == *" pair-log "* ]]; then
    echo "$(date +%s) phase pair-log" >> $S/times.txt
    D129_RESTAND=1 job B log1 "${L1[@]}" & p1=$!; D129_RESTAND=1 job B log2 "${L2[@]}" & p2=$!; wait $p1 $p2
fi
if [[ " $P " == *" pair-ev "* ]]; then
    echo "$(date +%s) phase pair-ev" >> $S/times.txt
    job B ev1 "${E1[@]}" & p1=$!; job B ev2 "${E2[@]}" & p2=$!; wait $p1 $p2
fi
if [[ " $P " == *" mixed "* ]]; then  # a log job and a student evaluation at once (the common case of two per GPU)
    echo "$(date +%s) phase mixed" >> $S/times.txt
    D129_RESTAND=1 job C log1 "${L1[@]}" & p1=$!; job C ev1 "${E1[@]}" & p2=$!; wait $p1 $p2
fi
# no teacher pair: one teacher evaluation alone peaks at 9793 MiB (2026-12-29 run), so teacher evaluations stay one per GPU
echo "$(date +%s) phase done" >> $S/times.txt
kill $poller
exec {lk}>&-
echo "$(date -Iseconds) released slot $G" >> $S/times.txt
{
    dkc() { docker run --rm -v $S:/s -v $src:/c:ro -v $HOME/tdmpc2/research/scripts:/k:ro simdist:latest python /k/d54_cmp2.py "$@"; }
    for n in none100_n_194011; do echo "== log $n: A (alone) vs B (with a log job) | C (with an evaluation) | d141 (1 per GPU)"; dkc log /s/A/logs/$n /s/B/logs/$n /s/C/logs/$n /c/logs/$n; done
    for e in 1.00/0/none-d119_k099_ens_n_s141000 1.00/0/legFR0-teacher_FR_n_s141000; do echo "== eval $e"; dkc eval /s/A/eval/$e/planner_eval.json $( [[ -e $S/B/eval/$e ]] && echo /s/B/eval/$e/planner_eval.json) $( [[ -e $S/C/eval/$e ]] && echo /s/C/eval/$e/planner_eval.json) /c/eval/$e/planner_eval.json; done
} > $S/compare.txt 2>&1
echo "$(date -Iseconds) smoke done" >> $S/times.txt
