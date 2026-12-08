#!/usr/bin/env bash
# Start design 45 once the design 44 driver has finished (they share GPUs).
while [ ! -e /mnt/newssd/cjkim/td/d44/irg3/finished.txt ] && ps -eo args | grep -q "[b]ash scripts/d44_run.sh"; do sleep 30; done
exec bash scripts/d45_run.sh
