#!/bin/bash
# One (cell, seed) chain of design 32 (design 31's pipeline with the end-of-step rewrite, a stronger torque limit).
# Usage: TD=research/scripts/td4.sh LOG=/path/logs ROOT=/mnt/newssd/cjkim/td/d32 [EXTRA="..."] d32_chain.sh CELL SEED
cell=$1; s=$2; G=$(( ${SLOT:-0} % ${NGPU:-4} )); L=$LOG/${cell}_s$s.log
for step in adapt retrain simcheck gate; do
	echo "### $step (gpu $G) $(date)" >> $L
	GPU=$G $TD research/scripts/d31.py $step --cell $cell --seed $s --out_root $ROOT --tf_mode E $EXTRA >> $L 2>&1 < /dev/null || { echo "### FAILED $step" >> $L; exit 0; }
done
echo "### K1 control under the limit (gpu $G) $(date)" >> $L
GPU=$G $TD research/scripts/d31.py xeval --src K1 --cell $cell --seed $s --out_root $ROOT --tf_mode E $EXTRA >> $L 2>&1 < /dev/null
echo "### CHAIN DONE $(date)" >> $L
