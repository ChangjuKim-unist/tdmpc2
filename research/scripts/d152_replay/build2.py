"""등록 안 함: per-session 25-row blocks with both models (L: L.npz rep L, A: scores.npz rep A) on the same rows."""
import json, sys, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/rml/tdmpc2/research/scripts")
from d90_lib import Scores
ROOT = Path(__file__).parent
CONDS = ["0", "n", "h1", "h2", "d1", "d2"]
CELLS = ["none", "pcap30", "pcap33", "pcap36", "pcap43", "legFR0", "legFL0", "legRR0", "legRL0", "pall35", "pall50", "pall75"]
B = 25
out = {}
for c in CONDS:
    d = ROOT / f"c_{c}"
    ZL = Scores(str(d / "L.npz")); ZA = Scores(str(d / "scores.npz"))
    assert ZL.names == ZA.names
    for cell in CELLS:
        key, s = next(iter(json.loads((d / f"identification_{cell}.json").read_text()).items()))
        rows = []; cL = np.zeros(34); cA = np.zeros(34); cF = np.zeros(76); n = 0; wb = fb = 0
        for k, nm in enumerate(s["ident_logs"]):
            for sp in ("s03", "s06"):
                XL = ZL.z[f"{nm}/{sp}/L/coarse"]; XA = ZA.z[f"{nm}/{sp}/A/coarse"]; XF = ZA.z[f"{nm}/{sp}/A/fine"]
                assert XL.shape == XA.shape and np.array_equal(ZL.z[f"{nm}/{sp}/tick"], ZA.z[f"{nm}/{sp}/tick"])
                t = ZA.z[f"{nm}/{sp}/tick"]; W = ZA.z[f"{nm}/{sp}/walk"]; Fl = ZA.z[f"{nm}/{sp}/fall"]
                for i in range(0, len(XA), B):
                    cL = cL + XL[i:i + B].sum(0, dtype=np.float64); cA = cA + XA[i:i + B].sum(0, dtype=np.float64); cF = cF + XF[i:i + B].sum(0, dtype=np.float64); n += len(XA[i:i + B])
                    tt = int(t[min(i + B, len(XA)) - 1])
                    rows.append((k, sp, n, (wb + W[tt]) / 50, fb + int(Fl[tt]), cL.copy(), cA.copy(), cF.copy()))
                wb += int(W[-1]); fb += int(Fl[-1])
        out[(c, cell)] = rows
pickle.dump((out, ZA.names), open(ROOT / "blocks_LA25.pkl", "wb"))
print("ok", len(out))
