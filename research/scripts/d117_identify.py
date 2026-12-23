"""Design 117 identification: d116_identify.py (class setting, confirmation walk), then the size from both identification sets.
For each replicate whose first set said "cap" (so the second set was walked), the size is read again from the 12 identification
logs (first + second set, same TI and READ) with the same offset: c = round(read(first + second) - offset, 2); err, lo, lo_nofloor
and covered follow d100_identify.py. When replicate A is confirmed "cap", the session range "lo" is replaced by the new A lo.
The first-set values are kept as c_first / err_first / lo_first / covered_first.
Arguments as d100_identify.py. Usage (simdist image): D102_CLASS="A M N" d117_identify.py SCORES.npz OUT.json TRUE ... READ"""
import json
import runpy
import sys
from pathlib import Path

here = Path(__file__).parent
runpy.run_path(str(here / "d116_identify.py"), run_name="__main__")
sys.path.insert(0, str(here))
import d90_lib  # noqa: E402
from d100_identify import DOWN, FLOOR, WIDTH, read  # noqa: E402

Z = d90_lib.Scores(sys.argv[1])
out, true = Path(sys.argv[2]), float(sys.argv[3])
TI = float(sys.argv[9])
tau = None if sys.argv[15] == "argmin" else float(sys.argv[15][2:])
res = json.loads(out.read_text())
for key, s in res.items():
    for rep in "AB":
        r = s[rep]
        if r["confirm"] is None:  # first set not "cap": the second set was not walked, size as d100_identify.py
            continue
        for k in ("c", "raw", "err", "lo", "lo_nofloor", "covered"):
            r[f"{k}_first"] = r[k]
        raw = read(Z, s["ident_logs"] + s["confirm_logs"], TI, rep, tau)
        c = round(raw - r["offset"], 2)
        lo = round(max(c - DOWN, FLOOR), 2)
        r.update(raw=raw, c=c, err=round(c - true, 2), lo=lo, lo_nofloor=round(c - DOWN, 2),
                 covered=bool(lo - 1e-6 <= true <= lo + WIDTH + 1e-6))
    if s["A"]["cls"] == "cap":
        s["lo"] = s["A"]["lo"]
    a = s["A"]
    print(f"size 12 logs {true:.2f} {key}: class {a['cls']} c {a['c']:.2f} (first set {a.get('c_first', a['c']):.2f}) err {a['err']:+.2f} "
          f"range U({a['lo']:.2f}, {a['lo'] + WIDTH:.2f}) covered {a['covered']}{'' if 'lo' in s else ' (no range: not cap)'}")
out.write_text(json.dumps(res, indent=1) + "\n")
