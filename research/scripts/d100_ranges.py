"""Design 100: retraining ranges from identification_*.json (plus the floor range), reusing students of designs 95-97 whose files
exist, else a new prefix dNEW_ (NEW default 100; design 101 passes 101). Host python3. Usage: d100_ranges.py TD [NEW] > ranges.txt
Design 130: D100_REUSE = the design numbers whose students are reused (default "95 96 97"; design 130 adds 128, same recipe).
Design 140: the words of D100_REUSE may be run names such as 134h1 (folder dWORD, prefix dWORD_)."""
import glob
import json
import os
import sys

los = sorted({s["lo"] for f in glob.glob("identification_*.json") for s in json.load(open(f)).values() if "lo" in s} | {0.28})
for lo in los:
    k = "k%03d" % round(lo * 100)
    have = [d for d in os.environ.get("D100_REUSE", "95 96 97").split() if os.path.isfile("%s/d%s/run/checkpoints/students/d%s_%s_p4_76/params.pkl" % (sys.argv[1], d, d, k))]
    print("%.2f %.2f d%s_%s" % (lo, lo + 0.10, have[0] if have else (sys.argv[2] if len(sys.argv) > 2 else 100), k))
