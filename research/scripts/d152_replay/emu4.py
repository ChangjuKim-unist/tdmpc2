"""등록 안 함: design-152 candidate on dev. Walker unchanged (v3: ALL line = gs_trig; v4: ALL line or fall trigger = fs_trig);
decision = one stop rule on replicate A over none/cap/ALL (25-row blocks, margin >= A over every other family, walking >= N s);
budget end: leader if it beats none by A, else none. ALL by R: R finishes the current log, then 2 offsets."""
import emu3, emu2
from emu3 import *
import numpy as np
base = emu2.session2
def make(walker):
    def sess(c, cell, mode, A, N, B):
        I = info[(c, cell)]; rows = out[(c, cell)]
        trig = I["gt"] if walker == "v3" else I["ft"]
        arm = I["G"] if walker == "v3" else I["FS"]
        r = base(c, cell, mode, A, N, 99.0)
        gb = trig.get("block")
        if gb is not None:
            w = np.array([x[3] for x in rows])
            # the walker fires at block gb; the stop rule's decision block (first block with the margin) is compared by time
            tdec = r["t"] if not r["path"].startswith("none*") and not r["path"].endswith("*") else 1e9
            if w[gb] <= tdec:
                return dict(path="W", t=float(w[gb]), route=arm["route"], oc=arm["outcome"], ident=arm["ident_falls"], test=arm["test_falls"])
        return r
    return sess
def runw(walker, A, N, verbose=False):
    emu2.session2 = make(walker)
    R = run("A", A, N, 99, verbose=verbose)
    ref = "totG" if walker == "v3" else "totFS"
    return R, ref
if __name__ == "__main__":
    import sys
    for walker in ("v3", "v4"):
        for A in [1.02]:
            for N in [1, 5, 10, 19.5, 30, 39.5]:
                R, ref = runw(walker, A, N)
                print(f"walker {walker} A={A} N={N}: total {R['tot']} vs v3 {R['totG']} v4(FS) {R['totFS']} | lower-than-v3 {R['lower']} higher {R['higher']} | unknown {R['unk']} tests-unknown {R['tests_unk']} | t " + " ".join(f"{k}={v:.0f}" for k, v in R['t'].items()))
