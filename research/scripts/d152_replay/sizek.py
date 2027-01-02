"""등록 안 함: cap size read from the first k first-set logs (+ second set) and J offsets (lb read tau 0.002, replicate A, TI 10 s)."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/rml/tdmpc2/research/scripts")
import d90_lib
from d90_lib import Scores
TAU, TI, KNOWN = 0.002, 10, 0.36
def read(Z, names, rep="A"):
    Jm = sum(Z.z[f"{n}/{s}/{rep}/fine"][Z.ticks(n, s, TI)].sum(0) for n in names for s in ("s03", "s06") if f"{n}/{s}/{rep}/fine" in Z.z)
    return float(Z.caps[int(np.nonzero(Jm <= Jm.min() * (1 + TAU))[0][0])])
def outcome(true, c):
    if c <= 0.30 + 1e-9: return "fallback"
    lo = round(max(c - 0.02, 0.28), 2)
    return "right" if lo - 1e-6 <= true <= lo + 0.10 + 1e-6 else "wrong"
CONDS = ["0", "n", "h1", "h2", "d1", "d2"]
if __name__ == "__main__":
    rows = []
    for c in CONDS:
        Z = Scores(f"c_{c}/scores.npz")
        d90_lib.DROP06 = set(open("/dev/null").read().split())
        for cell in ["pcap30", "pcap33", "pcap36", "pcap43"]:
            key, s = next(iter(json.load(open(f"c_{c}/identification_{cell}.json")).items()))
            true = s["true"]
            res = {}
            for J in (2, 6):
                off = round(read(Z, s["offset_logs"][:J]) - KNOWN, 2)
                for k in range(1, 7):
                    cc = round(read(Z, s["ident_logs"][:k]) - off, 2)
                    res[(J, k)] = (cc, outcome(true, cc))
                cc = round(read(Z, s["ident_logs"] + s["confirm_logs"]) - off, 2)
                res[(J, 12)] = (cc, outcome(true, cc))
            rows.append((c, cell, true, res))
    import pickle; pickle.dump(rows, open("sizek.pkl", "wb"))
    for J in (2, 6):
        print(f"== offsets J={J}: per k (first-set logs used; 12 = first + second set): right / fallback / wrong over 24 pcap sessions")
        for k in list(range(1, 7)) + [12]:
            oc = [r[3][(J, k)][1] for r in rows]
            print(f"  k={k:2d} right={oc.count('right'):2d} fallback={oc.count('fallback'):2d} wrong={oc.count('wrong'):2d}  " + " ".join(f"{r[0]}/{r[1][4:]}:{r[3][(J,k)][0]:.2f}{r[3][(J,k)][1][0]}" for r in rows))
