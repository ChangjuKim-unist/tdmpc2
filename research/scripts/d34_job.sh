#!/bin/bash
# One job of design 34. Usage: TD=research/scripts/td4.sh LOG=/path/logs [EXTRA="..."] d34_job.sh CELL SEED
c=$1; s=$2; G=$(( ${SLOT:-0} % ${NGPU:-4} )); L=$LOG/${c##*__}_s$s.log
echo "### $c $s (gpu $G) $(date)" >> $L
GPU=$G $TD research/scripts/d34.py eval --cell $c --seed $s $EXTRA >> $L 2>&1 < /dev/null || echo "### FAILED" >> $L
echo "### JOB DONE $(date)" >> $L
