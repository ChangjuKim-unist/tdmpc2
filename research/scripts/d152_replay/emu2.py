"""등록 안 함: dev emulation of design S (leg line first, unchanged; one sequential test on evidence E over none/cap/ALL):
at each 25-row block with walking >= N s: if ALL leads and its margin >= B -> W path (G's W walk from log j: W logs j..6 + 6 W offsets,
route by c_W); elif the leader's margin >= A -> decide it (none; cap: first set + second set s03 + 6 offsets, c from 12 logs; ALL: R
stops, 2 R offsets, c from the rows so far). Budget end (6 logs): the leader if it beats none by A, else none.
W-path falls = R falls before the switch block + the W part of G or FS (their identification falls minus R falls before their switch
block) when they switched in the same log j; otherwise unknown (marked)."""
import sys
import numpy as np
from emu import *
def wpart(c, cell, j):
    I = info[(c, cell)]; rows = out[(c, cell)]
    for arm, trig in (("G", I["gt"]), ("FS", I["ft"])):
        if trig.get("block") is not None and trig.get("j") == j:
            a = I[arm] if arm == "G" else I["FS"]
            return a["ident_falls"] - int(rows[trig["block"]][4]), a["route"], a["c"], a["test_falls"]
    return None
NW = 1.0
def session2(c, cell, mode, A, N, B):
    rows = out[(c, cell)]; I = info[(c, cell)]; s = I["s"]; Z = Zs[c]
    FE = evid(rows, mode); o = np.argsort(FE, 1); ar = np.arange(len(FE))
    mg = np.exp(FE[ar, o[:, 1]] - FE[ar, o[:, 0]]); allm = np.exp(np.minimum(FE[:, 0], FE[:, 1]) - FE[:, 2])
    w = np.array([r[3] for r in rows]); fl = np.array([r[4] for r in rows]); k = np.array([r[0] for r in rows])
    wi = np.nonzero((w >= NW) & (allm >= B))[0]; ai = np.nonzero((w >= N) & (mg >= A))[0]
    i_w = int(wi[0]) if len(wi) else None; i_a = int(ai[0]) if len(ai) else None
    if i_w is not None and (i_a is None or i_w <= i_a):
        j = int(k[i_w]) + 1
        wp = wpart(c, cell, j)
        if wp is None:
            return dict(path="W?", t=float(w[i_w]), route="allens?", oc="?", ident=None, test=None, rbefore=int(fl[i_w]))
        part, route, cw, test = wp
        return dict(path="W", t=float(w[i_w]), route=route, oc=outcome(cell, route, cw, s["true"]), ident=int(fl[i_w]) + part, test=test)
    if i_a is not None:
        i = i_a; fam = F3[o[i, 0]]; end = False
    else:
        i = len(rows) - 1; b = int(o[i, 0]); end = True
        fam = F3[b] if (b != 0 and np.exp(FE[i, 0] - FE[i, b]) >= A) else "none"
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
    test = None
    for arm in ("G", "E", "ET", "FS"):
        a = I.get(arm)
        if a and a["route"] == route and (route != "cap" or abs(a["c"] - cc) < 1e-9):
            test = a["test_falls"]; break
    return dict(path=fam + ("*" if end else ""), t=float(w[i]), route=route, oc=outcome(cell, route, cc, s["true"]), ident=ident, test=test)
def run(mode, A, N, B, verbose=False):
    tot = 0; totG = 0; totFS = 0; lower = []; higher = []; unk = []; capW = []; tests_unk = 0; fam_t = {}
    rows_out = []
    for cell in NONLEG:
        for c in CONDS:
            r = session2(c, cell, mode, A, N, B); I = info[(c, cell)]; G = I["G"]; FS = I["FS"]
            if (cell.startswith("pcap") or cell == "none") and r["path"].startswith("W"): capW.append(f"{cell}/{c}")
            if r["ident"] is None:
                unk.append(f"{cell}/{c}"); continue
            t = r["test"] if r["test"] is not None else G["test_falls"]
            tests_unk += r["test"] is None
            tot += r["ident"] + t; totG += G["ident_falls"] + G["test_falls"]; totFS += FS["ident_falls"] + FS["test_falls"]
            if RANK[r["oc"]] < RANK[G["outcome"]]: lower.append(f"{cell}/{c}")
            if RANK[r["oc"]] > RANK[G["outcome"]]: higher.append(f"{cell}/{c}")
            fam_t.setdefault(TRUTH[cell], []).append(r["t"])
            rows_out.append((cell, c, r, G, FS))
    if verbose:
        for cell, c, r, G, FS in rows_out:
            print(f"  {cell:7s} {c:3s} {r['path']:6s} t={r['t']:6.1f} {r['route']:7s} {r['oc']:8s} ident={r['ident']:3d} test={r['test']} | v3 {G['route']:7s} {G['outcome']:8s} ident={G['ident_falls']:3d} d={G['decision_s']:5.0f} | FS ident={FS['ident_falls']}")
    return dict(tot=tot, totG=totG, totFS=totFS, lower=lower, higher=higher, unk=unk, capW=capW, tests_unk=tests_unk,
                t={k: float(np.mean(v)) for k, v in fam_t.items()})
if __name__ == "__main__":
    mode = sys.argv[1]
    for A in [1.02, 1.03, 1.05, 1.08, 1.10, 1.15]:
        for N in [1, 2, 5]:
            for B in [1.15, 1.2, 1.25, 1.3, 9]:
                R = run(mode, A, N, B)
                print(f"A={A} N={N} B={B}: total(known) {R['tot']} vs v3 {R['totG']} FS {R['totFS']} | lower {R['lower']} higher {R['higher']} | W unknown {R['unk']} | capW {R['capW']} | t " + " ".join(f"{k}={v:.0f}" for k, v in R['t'].items()))
