#!/bin/bash
# One (control, seed) retraining of design 29. Usage: TD=research/scripts/td.sh LOG=/path/logs [EXTRA="..."] d29_job.sh CTRL SEED
# The GPU is SLOT % NGPU (xargs --process-slot-var=SLOT).
c=$1; s=$2; G=$(( ${SLOT:-0} % ${NGPU:-4} )); L=$LOG/${c}_s$s.log
echo "### retrain $c $s (gpu $G) $(date)" >> $L
GPU=$G $TD research/scripts/d29.py retrain --ctrl $c --seed $s $EXTRA >> $L 2>&1 < /dev/null || echo "### FAILED" >> $L
echo "### JOB DONE $(date)" >> $L
