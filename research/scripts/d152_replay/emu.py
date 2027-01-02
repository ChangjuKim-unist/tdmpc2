"""등록 안 함: dev emulation of the single sequential class test for non-leg sessions (legs: leg line first, unchanged).
Paths: none (6 R logs), cap (first set + second set s03 + 6 offsets, c from 12 logs), ALL by R (stop at the decision block, 2 offsets,
c from the rows so far), ALL by the walker (variant G: the existing ALL line / G path, results from gs.json)."""
import json, sys, pickle
import numpy as np
sys.path.insert(0, "/home/rml/tdmpc2/research/scripts")
import d90_lib
from d90_lib import Scores, cls
from seq2 import out, names, FAMS, TRUTH, idx, NONE
TAU, TI, KNOWN = 0.002, 10, 0.36
F3 = ["none", "cap", "ALL"]
RANK = {"right": 2, "fallback": 1, "missed": 0, "wrong": 0}
CONDS = ["0", "n", "h1", "h2", "d1", "d2"]
NONLEG = ["none", "pcap30", "pcap33", "pcap36", "pcap43", "pall35", "pall50", "pall75"]
Zs, info = {}, {}
for c in CONDS:
    Zs[c] = Scores(f"c_{c}/scores.npz")
    g = json.load(open(f"c_{c}/gs.json"))["cells"]; fs = json.load(open(f"c_{c}/fs.json"))["cells"]
    gt = json.load(open(f"c_{c}/gs_trig.json")); ft = json.load(open(f"c_{c}/fs_trig.json"))
    for cell in NONLEG:
        key, s = next(iter(json.load(open(f"c_{c}/identification_{cell}.json")).items()))
        info[(c, cell)] = dict(s=s, G=g[cell]["arms"]["G"], E=g[cell]["arms"]["E"], ET=g[cell]["arms"].get("ET"), FS=fs[cell]["arms"]["G"],
                               gt=gt[cell], ft=ft[cell])
def read_logs(Z, logs, slots=("s03", "s06")):
    Jm = sum(Z.z[f"{n}/{s}/A/fine"][Z.ticks(n, s, TI)].sum(0) for n in logs for s in slots if f"{n}/{s}/A/fine" in Z.z)
    return float(Z.caps[int(np.nonzero(Jm <= Jm.min() * (1 + TAU))[0][0])])
def read_cum(Z, cF):
    return float(Z.caps[int(np.nonzero(cF <= cF.min() * (1 + TAU))[0][0])])
def falls_logs(Z, logs, slots=("s03", "s06")):
    return sum(int(Z.z[f"{n}/{s}/fall"][-1]) for n in logs for s in slots if f"{n}/{s}/fall" in Z.z)
def outcome(cell, route, c=None, true=None):
    if cell == "none": return "right" if route == "none" else "wrong"
    if cell.startswith("pcap"):
        if route == "cap":
            lo = round(max(c - 0.02, 0.28), 2); return "right" if lo - 1e-6 <= true <= lo + 0.10 + 1e-6 else "wrong"
        return {"guard": "fallback", "none": "missed"}.get(route, "wrong")
    return {"allens": "right", "guard": "fallback", "none": "missed"}.get(route, "wrong")
def evid(rows, mode):
    JL = np.array([r[5] for r in rows]); JA = np.array([r[6] for r in rows])
    EL = np.log(JL / JL[:, [NONE]]); EA = np.log(JA / JA[:, [NONE]])
    E = {"A": EA, "L": EL, "sum": EL + EA}[mode]
    FE = np.stack([E[:, idx[f]].min(1) for f in F3], 1)
    return FE
def session(c, cell, mode, A, N, walker="G"):
    rows = out[(c, cell)]; I = info[(c, cell)]; s = I["s"]; Z = Zs[c]
    FE = evid(rows, mode)
    o = np.argsort(FE, 1); ar = np.arange(len(FE))
    mg = np.exp(FE[ar, o[:, 1]] - FE[ar, o[:, 0]])
    w = np.array([r[3] for r in rows]); fl = np.array([r[4] for r in rows])
    hit = np.nonzero((mg >= A) & (w >= N))[0]
    if len(hit):
        i = int(hit[0]); fam = F3[o[i, 0]]; end = False
    else:
        i = len(rows) - 1; b = int(o[i, 0]); end = True
        fam = F3[b] if (b != 0 and np.exp(FE[i, 0] - FE[i, b]) >= A) else "none"
    # walker G: the existing ALL line fires before the class decision -> G path (gs.json arm G)
    gblock = I["gt"].get("block")
    if walker == "G" and gblock is not None:
        # gs_trig block index is in 25-row block units over the first-set logs (same series form)
        if gblock <= i:
            G = I["G"]
            return dict(fam="ALL(W)", t=None, route=G["route"], oc=G["outcome"], ident=G["ident_falls"], test=G["test_falls"], end=False, c=G["c"], note="G path")
    if fam == "none":
        ident = falls_logs(Z, s["ident_logs"]); route = "none"; cc = None
    elif fam == "cap":
        d90_lib.DROP06 = set(s["confirm_logs"])
        off = round(read_logs(Z, s["offset_logs"]) - KNOWN, 2)
        cc = round(read_logs(Z, s["ident_logs"] + s["confirm_logs"]) - off, 2)
        d90_lib.DROP06 = set()
        ident = falls_logs(Z, s["ident_logs"]) + falls_logs(Z, s["confirm_logs"], ("s03",)) + falls_logs(Z, s["offset_logs"])
        route = "cap" if cc > 0.30 + 1e-9 else "guard"
    else:
        off = round(read_logs(Z, s["offset_logs"][:2]) - KNOWN, 2)
        cc = round(read_cum(Z, rows[i][7]) - off, 2)
        ident = int(fl[i]) + falls_logs(Z, s["offset_logs"][:2])
        route = "allens" if cc > 0.30 + 1e-9 else "guard"
    oc = outcome(cell, route, cc, s["true"])
    # test falls: reuse an arm with the same route (and same c for cap)
    test = None
    for arm in ("G", "E", "ET", "FS"):
        a = I.get(arm)
        if a and a["route"] == route and (route != "cap" or abs(a["c"] - cc) < 1e-9):
            test = a["test_falls"]; break
    return dict(fam=fam, t=float(w[i]), route=route, oc=oc, ident=ident, test=test, end=end, c=cc, note="")
if __name__ == "__main__":
    mode, A, N, walker = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    tot = dict(new=0, G=0, FS=0); lower = []; higher = []; unk = 0
    fam_s = {}
    print(f"|cell|cond|new fam|t (s)|route|outcome|ident falls|test|v3 route|v3 outcome|v3 ident|v3 test|FS ident|")
    for cell in NONLEG:
        for c in CONDS:
            r = session(c, cell, mode, A, N, walker); I = info[(c, cell)]; G = I["G"]; FS = I["FS"]
            t = r["test"] if r["test"] is not None else G["test_falls"]
            if r["test"] is None: unk += 1
            tot["new"] += r["ident"] + t; tot["G"] += G["ident_falls"] + G["test_falls"]; tot["FS"] += FS["ident_falls"] + FS["test_falls"]
            if RANK[r["oc"]] < RANK[G["outcome"]]: lower.append(f"{cell}/{c}")
            if RANK[r["oc"]] > RANK[G["outcome"]]: higher.append(f"{cell}/{c}")
            fam_s.setdefault(TRUTH[cell], []).append((r["t"] if r["t"] is not None else float("nan"), G["decision_s"]))
            print(f"|{cell}|{c}|{r['fam']}{'*' if r['end'] else ''}|{r['t'] if r['t'] is None else round(r['t'],1)}|{r['route']}|{r['oc']}|{r['ident']}|{r['test'] if r['test'] is not None else '?'}|{G['route']}|{G['outcome']}|{G['ident_falls']}|{G['test_falls']}|{FS['ident_falls']}|")
    print(f"\nnon-leg total falls (ident + test): new {tot['new']} (test unknown in {unk} cells, v3 test used), v3(G) {tot['G']}, FS {tot['FS']}")
    print("ranked lower than v3:", lower, " higher:", higher)
