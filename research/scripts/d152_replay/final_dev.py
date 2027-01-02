"""등록 안 함: dev summary of the chosen setting (A = 1.015, N = end of log 1 = 19.5 s; walker unchanged) vs v3 and v4 (FS):
per-family identification falls, test falls, identification walking seconds, outcomes; cap 0.30 cells."""
import emu5, emu2
from emu5 import *
import numpy as np
def walk_s(Z, logs, slots=("s03", "s06")):
    return sum(float(Z.z[f"{n}/{s}/walk"][-1]) / 50 for n in logs for s in slots if f"{n}/{s}/walk" in Z.z)
def walked(c, cell, r, ref):
    I = info[(c, cell)]; s = I["s"]; Z = Zs[c]
    p = r["path"]
    if p == "W": return ref["decision_s"]
    if r["route"] == "none" or p.endswith("*G"): return walk_s(Z, s["ident_logs"])
    if r["route"] in ("cap",) or (r["route"] == "guard" and p.startswith("cap")):
        return walk_s(Z, s["ident_logs"]) + walk_s(Z, s["confirm_logs"], ("s03",)) + walk_s(Z, s["offset_logs"])
    rows = out[(c, cell)]; w = np.array([x[3] for x in rows]); kk = np.array([x[0] for x in rows])
    k = int(kk[np.nonzero(w >= r["t"] - 1e-9)[0][0]])
    return walk_s(Z, s["ident_logs"][:k + 1]) + walk_s(Z, s["offset_logs"][:2])
A, N = 1.015, 19.5
for walker in ("v3", "v4"):
    emu2.session2 = make(walker)
    fams = {}; lower = []; higher = []; oc_new = {}; oc_ref = {}
    for cell in NONLEG:
        for c in CONDS:
            r = emu2.session2(c, cell, "A", A, N, 99); I = info[(c, cell)]; ref = I["G"] if walker == "v3" else I["FS"]
            t = r["test"] if r["test"] is not None else ref["test_falls"]
            f = fams.setdefault(fam_of(cell), dict(ni=0, nt=0, ri=0, rt=0, nw=0.0, rw=0.0))
            f["ni"] += r["ident"]; f["nt"] += t; f["ri"] += ref["ident_falls"]; f["rt"] += ref["test_falls"]
            f["nw"] += walked(c, cell, r, ref); f["rw"] += ref["decision_s"]
            oc_new[r["oc"]] = oc_new.get(r["oc"], 0) + 1; oc_ref[ref["outcome"]] = oc_ref.get(ref["outcome"], 0) + 1
            if RANK[r["oc"]] < RANK[ref["outcome"]]: lower.append(f"{cell}/{c}")
            if RANK[r["oc"]] > RANK[ref["outcome"]]: higher.append(f"{cell}/{c}:{ref['outcome']}->{r['oc']}")
            if cell == "pcap30" and walker == "v3":
                print(f"  pcap30 {c:3s}: S {r['path']:5s} at {r['t']:5.1f} s -> {r['route']:6s} {r['oc']:8s} ident falls {r['ident']:2d} | v3 {ref['route']:6s} {ref['outcome']:8s} ident falls {ref['ident_falls']:2d}")
    print(f"== reference {walker if walker=='v3' else 'v4 (v3 + FS)'}: ranked lower {lower}; higher {higher}")
    print(f"   outcomes S {oc_new} | ref {oc_ref}")
    tn = sum(f['ni'] + f['nt'] for f in fams.values()); tr = sum(f['ri'] + f['rt'] for f in fams.values())
    print(f"   non-leg total falls S {tn} vs ref {tr}")
    for k, f in fams.items():
        print(f"   {k:4s}: ident falls S {f['ni']:3d} ref {f['ri']:3d} | test falls S {f['nt']:3d} ref {f['rt']:3d} | ident walking s (sum over 6 conditions) S {f['nw']:6.0f} ref {f['rw']:6.0f}")
