#!/bin/bash
# One job of design 35. Usage: TD=research/scripts/td.sh LOG=/path/logs [EXTRA="..."] d35_job.sh CELL SEED KIND
# KIND: h3 | h5 | h10 (PRE, PLAIN, RET at that horizon), pi (PI_PRE, PI_RET), kstep
c=$1; s=$2; k=$3; G=$(( ${SLOT:-0} % ${NGPU:-4} + ${GOFF:-0} )); L=$LOG/${c##*__}_s${s}_$k.log
echo "### $c $s $k (gpu $G) $(date)" >> $L
case $k in
  h*) A="eval --horizon ${k#h}";;
  pi) A="eval --arms PI_PRE,PI_RET";;
  kstep) A="kstep";;
esac
GPU=$G $TD research/scripts/d35.py $A --cell $c --seed $s $EXTRA >> $L 2>&1 < /dev/null || echo "### FAILED" >> $L
echo "### JOB DONE $(date)" >> $L
