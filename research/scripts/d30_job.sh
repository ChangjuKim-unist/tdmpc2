#!/bin/bash
# One seed of design 30. Usage: TD=research/scripts/td.sh LOG=/path/logs [EXTRA="..."] d30_job.sh SEED
# The GPU is SLOT % NGPU (xargs --process-slot-var=SLOT).
s=$1; G=$(( ${SLOT:-0} % ${NGPU:-4} )); L=$LOG/DR_s$s.log
echo "### retrain DR $s (gpu $G) $(date)" >> $L
GPU=$G $TD research/scripts/d30.py retrain --seed $s $EXTRA >> $L 2>&1 < /dev/null || echo "### FAILED" >> $L
echo "### JOB DONE $(date)" >> $L
