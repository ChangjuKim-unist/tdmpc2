"""등록 안 함: dev-only offline replay of a single sequential test (one cumulative evidence score per hypothesis).
Builds per-session block sequences over R's first-set logs (s03, s06 per log, in order) and caches them to blocks_{model}.npz."""
import json, sys, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/rml/tdmpc2/research/scripts")
from d90_lib import Scores, cls
ROOT = Path(__file__).parent
CONDS = ["0", "n", "h1", "h2", "d1", "d2"]
CELLS = ["none", "pcap30", "pcap33", "pcap36", "pcap43", "legFR0", "legFL0", "legRR0", "legRL0", "pall35", "pall50", "pall75"]

def build(model, block):
    out = {}
    for c in CONDS:
        d = ROOT / f"c_{c}"
        Z = Scores(str(d / ("L.npz" if model == "L" else "scores.npz")))
        rep = model
        names = Z.names
        for cell in CELLS:
            ident = json.loads((d / f"identification_{cell}.json").read_text())
            key, s = next(iter(ident.items()))
            logs = s["ident_logs"]
            rows = []  # (log k, slot, rows cum, walk s cum, falls cum, J cum)
            cum = np.zeros(len(names)); n = 0; wbase = 0; fbase = 0
            for k, nm in enumerate(logs):
                for sp in ("s03", "s06"):
                    X = Z.z[f"{nm}/{sp}/{rep}/coarse"]; t = Z.z[f"{nm}/{sp}/tick"]
                    W = Z.z[f"{nm}/{sp}/walk"]; Fl = Z.z[f"{nm}/{sp}/fall"]
                    for i in range(0, len(X), block):
                        cum = cum + X[i:i + block].sum(0, dtype=np.float64); n += len(X[i:i + block])
                        tt = int(t[min(i + block, len(X)) - 1])
                        rows.append((k, sp, n, (wbase + W[tt]) / 50, fbase + int(Fl[tt]), cum.copy()))
                    wbase += int(W[-1]); fbase += int(Fl[-1])
            out[(c, cell)] = rows
    return out, names

if __name__ == "__main__":
    model, block = sys.argv[1], int(sys.argv[2])
    out, names = build(model, block)
    pickle.dump((out, names), open(ROOT / f"blocks_{model}{block}.pkl", "wb"))
    print("ok", len(out))
