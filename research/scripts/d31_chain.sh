#!/bin/bash
# One (cell, seed) chain of design 31. Usage: TD=research/scripts/td4.sh LOG=/path/logs [EXTRA="..."] d31_chain.sh CELL SEED
# The GPU is SLOT % NGPU (xargs --process-slot-var=SLOT). Every step is a no-op when it does not apply to the pair.
cell=$1; s=$2; G=$(( ${SLOT:-0} % ${NGPU:-4} )); L=$LOG/${cell}_s$s.log
for step in adapt retrain simcheck gate; do
	echo "### $step (gpu $G) $(date)" >> $L
	GPU=$G $TD research/scripts/d31.py $step --cell $cell --seed $s $EXTRA >> $L 2>&1 < /dev/null || { echo "### FAILED $step" >> $L; exit 0; }
done
echo "### CHAIN DONE $(date)" >> $L
