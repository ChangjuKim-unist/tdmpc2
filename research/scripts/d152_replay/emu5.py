"""등록 안 함: emu4 + end rule variant: at the budget end, if the leading fault family beats none by A -> guard, else none."""
import emu4, emu2, emu3
from emu4 import *
import numpy as np
END = "guard"
core = emu3.session3
def sess_end(c, cell, mode, A, N, B):
    r = core(c, cell, mode, A, N, B)
    if END == "guard" and r["path"] in ("cap*", "ALL*"):
        I = info[(c, cell)]; s = I["s"]; Z = Zs[c]
        ident = falls_logs(Z, s["ident_logs"]); route = "guard"
        test = None
        for arm in ("G", "E", "ET", "FS"):
            a = I.get(arm)
            if a and a["route"] == route: test = a["test_falls"]; break
        r = dict(path=r["path"] + "G", t=120.0, route=route, oc=outcome(cell, route), ident=ident, test=test)
    return r
emu4.base = sess_end
def fam_of(cell):
    return "leg" if cell.startswith("leg") else ("cap" if cell.startswith("pcap") else ("ALL" if cell.startswith("pall") else "none"))
if __name__ == "__main__":
    import sys
    A, N = float(sys.argv[1]), float(sys.argv[2])
    for walker in ("v3", "v4"):
        emu2.session2 = make(walker)
        fams = {}
        lower = []; higher = []
        for cell in NONLEG:
            for c in CONDS:
                r = emu2.session2(c, cell, "A", A, N, 99); I = info[(c, cell)]; ref = I["G"] if walker == "v3" else I["FS"]
                t = r["test"] if r["test"] is not None else ref["test_falls"]
                f = fams.setdefault(fam_of(cell), dict(new_i=0, new_t=0, ref_i=0, ref_t=0, new_s=[], ref_s=[]))
                f["new_i"] += r["ident"]; f["new_t"] += t; f["ref_i"] += ref["ident_falls"]; f["ref_t"] += ref["test_falls"]
                f["new_s"].append(r["t"]); f["ref_s"].append(ref["decision_s"])
                if RANK[r["oc"]] < RANK[ref["outcome"]]: lower.append(f"{cell}/{c}")
                if RANK[r["oc"]] > RANK[ref["outcome"]]: higher.append(f"{cell}/{c}:{ref['outcome']}->{r['oc']}")
                if walker == "v4" and cell in ("pcap30",): print(f"   pcap30 {c}: {r['path']} t={r['t']:.1f} route {r['route']} {r['oc']} ident {r['ident']} | v4 {ref['route']} {ref['outcome']} ident {ref['ident_falls']}")
        print(f"== walker {walker} (reference = {'v3' if walker=='v3' else 'v4 (FS)'}), A={A}, N={N}: lower {lower}, higher {higher}")
        for k, f in fams.items():
            print(f"   {k:4s} ident falls new {f['new_i']:3d} ref {f['ref_i']:3d} | test new {f['new_t']:3d} ref {f['ref_t']:3d} | mean decision walk s new {np.mean(f['new_s']):5.1f} (to the class decision) ref {np.mean(f['ref_s']):5.1f} (d140 decision_s)")
