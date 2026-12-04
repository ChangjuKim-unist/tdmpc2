#!/bin/bash
# One job of design 33. Usage: TD=research/scripts/td4.sh LOG=/path/logs [EXTRA="..."] d33_job.sh CMD SEED [ARM]
c=$1; s=$2; arm=${3:-PLAIN}; G=$(( ${SLOT:-0} % ${NGPU:-4} )); L=$LOG/${c}_${arm}_s$s.log
echo "### $c $arm $s (gpu $G) $(date)" >> $L
GPU=$G $TD research/scripts/d33.py $c --seed $s --arm $arm $EXTRA >> $L 2>&1 < /dev/null || echo "### FAILED" >> $L
echo "### JOB DONE $(date)" >> $L
