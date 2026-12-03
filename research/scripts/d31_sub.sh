#!/bin/bash
# One (cell, seed) sub-chain of design 31 on the stored data of $SRC: refit -> retrain -> simcheck -> gate.
# Usage: TD=research/scripts/td4.sh LOG=/path/logs TAG=S SRC=/mnt/newssd/cjkim/td/d31 ROOT=/mnt/newssd/cjkim/td/d31S EXTRA="--family stiff" d31_sub.sh CELL SEED
cell=$1; s=$2; G=$(( ${SLOT:-0} % ${NGPU:-4} )); L=$LOG/${cell}_s${s}_$TAG.log
for step in refit retrain simcheck gate; do
	echo "### $step (gpu $G) $(date)" >> $L
	GPU=$G $TD research/scripts/d31.py $step --cell $cell --seed $s --out_root $ROOT --src_root $SRC $EXTRA >> $L 2>&1 < /dev/null || { echo "### FAILED $step" >> $L; exit 0; }
done
echo "### CHAIN DONE $(date)" >> $L
