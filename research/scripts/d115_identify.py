"""Design 115 identification: d102_identify.py (class setting from D102_CLASS), then the size gate on the cap decision.
For each session and replicate, a "cap" class whose read size c (offset-corrected, as written by d100_identify.py) is above
D115_GATE (default 0.55) becomes "none" (key "gated" true); when replicate A is gated, the session's range "lo" is removed, so
d100_ranges.py, d100_tests.py and d96_report.py treat it as not decided "cap" (a class failure in K2).
Arguments as d100_identify.py. Usage (simdist image): D102_CLASS="A M N" d115_identify.py SCORES.npz OUT.json TRUE ... READ"""
import json
import os
import runpy
import sys
from pathlib import Path

here = Path(__file__).parent
GATE = float(os.environ.get("D115_GATE", "0.55"))
runpy.run_path(str(here / "d102_identify.py"), run_name="__main__")
out = Path(sys.argv[2])
res = json.loads(out.read_text())
for key, s in res.items():
    for rep in "AB":
        r = s[rep]
        r["gated"] = bool(r["cls"] == "cap" and r["c"] > GATE + 1e-9)
        if r["gated"]:
            r["cls"] = "none"
    if s["A"]["gated"]:
        s.pop("lo", None)
    print(f"gate {GATE} {s['true']:.2f} {key}: A c {s['A']['c']:.2f} class {s['A']['cls']}{' (gated)' if s['A']['gated'] else ''} | "
          f"B c {s['B']['c']:.2f} class {s['B']['cls']}{' (gated)' if s['B']['gated'] else ''}")
out.write_text(json.dumps(res, indent=1) + "\n")
