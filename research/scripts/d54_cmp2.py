"""Design 142 scheduling smoke test (d54_smoke2.sh): compare log folders (npz arrays, csv/json/yaml text, truth) and two planner_eval.json files. Usage: d54_cmp2.py log A B [C] | eval A B [C]"""
import sys, json
from pathlib import Path
import numpy as np
mode, paths = sys.argv[1], [Path(p) for p in sys.argv[2:]]
def npz_eq(a, b):
    za, zb = np.load(a), np.load(b)
    if sorted(za.files) != sorted(zb.files):
        return "keys differ"
    d = [float(np.max(np.abs(za[k].astype(float) - zb[k].astype(float)))) if za[k].shape == zb[k].shape and za[k].size else (0.0 if za[k].shape == zb[k].shape else -1) for k in za.files if za[k].dtype.kind in "fiub"]
    return "equal" if all(x == 0 for x in d) else f"max diff {max(d)}"
if mode == "log":
    a = paths[0]
    for f in sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file() and p.name not in ("finished.txt", "lock", "run.log", "image-id.txt")):
        res = []
        for b in paths[1:]:
            if not (b / f).exists():
                res.append("missing"); continue
            if f.suffix == ".npz":
                res.append(npz_eq(a / f, b / f))
            else:
                res.append("equal" if (a / f).read_bytes() == (b / f).read_bytes() else "text differs")
        print(f, " | ".join(res))
else:
    def rows(p):
        d = json.loads(p.read_text())
        return d["rows"], d["protocol"]["quality"]
    a = rows(paths[0])
    for b in paths[1:]:
        r = rows(b)
        print(b, "rows equal" if r[0] == a[0] else "rows differ", "| quality equal" if r[1] == a[1] else "| quality differs",
              "| falls", sum(x["active_falls"] for x in a[0]), sum(x["active_falls"] for x in r[0]),
              "| return", round(float(np.mean([x["first_controlled_return"] for x in a[0]])), 4), round(float(np.mean([x["first_controlled_return"] for x in r[0]])), 4))
