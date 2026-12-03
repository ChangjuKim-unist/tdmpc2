#!/bin/bash
# One (cell, seed) chain of design 31. Usage: TD=research/scripts/td4.sh LOG=/path/logs ROOT=/mnt/newssd/cjkim/td/d31 [EXTRA="..."] d31_chain.sh CELL SEED
# adapt (rewrite T, root $ROOT), then two sub-chains side by side: rewrite T in $ROOT and rewrite E (refit on the same data) in ${ROOT}E.
# The GPU is SLOT % NGPU (xargs --process-slot-var=SLOT). Every step is a no-op when it does not apply to the pair.
cell=$1; s=$2; G=$(( ${SLOT:-0} % ${NGPU:-4} )); L=$LOG/${cell}_s$s
run() { # log-file, step, extra args
	echo "### $2 (gpu $G) $(date)" >> $1
	GPU=$G $TD research/scripts/d31.py $2 --cell $cell --seed $s $3 $EXTRA >> $1 2>&1 < /dev/null || { echo "### FAILED $2" >> $1; return 1; }
}
run $L.log adapt "--out_root $ROOT --tf_mode T" || exit 0
( for step in refit retrain simcheck gate; do run ${L}_E.log $step "--out_root ${ROOT}E --src_root $ROOT --tf_mode E" || exit 0; done; echo "### CHAIN DONE $(date)" >> ${L}_E.log ) &
for step in retrain simcheck gate; do run $L.log $step "--out_root $ROOT --tf_mode T" || break; done
echo "### CHAIN DONE $(date)" >> $L.log
wait
