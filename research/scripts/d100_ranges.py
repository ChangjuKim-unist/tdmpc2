"""Design 100: retraining ranges from identification_*.json (plus the floor range), reusing students of designs 95-97 whose files
exist, else a new prefix dNEW_ (NEW default 100; design 101 passes 101). Host python3. Usage: d100_ranges.py TD [NEW] > ranges.txt"""
import glob
import json
import os
import sys

los = sorted({s["lo"] for f in glob.glob("identification_*.json") for s in json.load(open(f)).values() if "lo" in s} | {0.28})
for lo in los:
    k = "k%03d" % round(lo * 100)
    have = [d for d in (95, 96, 97) if os.path.isfile("%s/d%d/run/checkpoints/students/d%d_%s_p4_76/params.pkl" % (sys.argv[1], d, d, k))]
    print("%.2f %.2f d%s_%s" % (lo, lo + 0.10, have[0] if have else (sys.argv[2] if len(sys.argv) > 2 else 100), k))
