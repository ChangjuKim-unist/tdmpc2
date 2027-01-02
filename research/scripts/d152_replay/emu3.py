"""등록 안 함: emu2 + (i) an ALL decision by R finishes the current log (c from whole logs 1..k, falls to the end of log k);
(ii) sessions that need logs nobody walked (cap path without second set / offsets) are marked unknown."""
import emu2
from emu2 import *
import numpy as np
orig = emu2.session2
def session3(c, cell, mode, A, N, B):
    try:
        r = orig(c, cell, mode, A, N, B)
    except AttributeError:
        return dict(path="cap?", t=float("nan"), route="cap?", oc="?", ident=None, test=None)
    if r["path"].startswith("ALL"):
        rows = out[(c, cell)]; I = info[(c, cell)]; s = I["s"]; Z = Zs[c]
        w = np.array([x[3] for x in rows]); kk = np.array([x[0] for x in rows])
        i = int(np.nonzero(w >= r["t"] - 1e-9)[0][0]); k = int(kk[i])
        logs = s["ident_logs"][:k + 1]
        off = round(read_logs(Z, s["offset_logs"][:2]) - KNOWN, 2)
        cc = round(read_logs(Z, logs) - off, 2)
        ident = falls_logs(Z, logs) + falls_logs(Z, s["offset_logs"][:2])
        route = "allens" if cc > 0.30 + 1e-9 else "guard"
        test = None
        for arm in ("G", "E", "ET", "FS"):
            a = I.get(arm)
            if a and a["route"] == route: test = a["test_falls"]; break
        r = dict(path=r["path"], t=float(w[np.nonzero(kk == k)[0][-1]]), route=route, oc=outcome(cell, route, cc, s["true"]), ident=ident, test=test, c=cc)
    return r
emu2.session2 = session3
if __name__ == "__main__":
    import sys
    mode, A, N, B = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    R = run(mode, A, N, B, verbose=True)
    print(f"total(known) {R['tot']} vs v3 {R['totG']} FS {R['totFS']} | lower {R['lower']} higher {R['higher']} | unknown {R['unk']} | capW {R['capW']} | tests unknown {R['tests_unk']}")
