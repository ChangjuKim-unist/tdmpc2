#!/usr/bin/env bash
# Unregistered look (design 116 result): per development table, count the size cells of each plan that break the design-101
# size limits (|mean error| > 0.05 or misses > 1 %), independent of the class setting. Run from research/results.
for f in d111_class_thresholds_distinct/dev.txt d114_start_varied_calibration/dev.txt d116_confirmation_walk/dev.txt; do
    echo "== $f"
    grep "^|model F · ident" "$f" | awk -F'|' '{split($4,e," "); m=$5; sub("%","",m); bad=(e[1]+0>0.05||e[1]+0<-0.05||m+0>1.0); n[$2]+=bad}
        END {ok=0; for (p in n) if (n[p]==0) ok++; print "plans with every size cell within limits:", ok; for (p in n) print n[p], "cells out:", p}' | sort -n
done
