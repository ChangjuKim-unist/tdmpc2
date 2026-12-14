"""Unregistered diagnostic 2: calibration with nominal + cap 0.4 + all-joint K_p walk k for k in 0.35, 0.50, 0.60, 0.75.
(a) stage-2 size on the design-77/78 cap and K_p logs (true class), both replicates; (b) whole sequential decision on the 72
logs (class correctness); (c) falls in each calibration walk (70 s per speed, design-72 count)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/run/scripts")
import d71_identify as I, d71_pilot as D, d72_identify as Q, d75_identify as E, d77_identify as M, d78_identify as T
TRUE = {"cap33": ("cap", .33), "cap48": ("cap", .48), "cap37": ("cap", .37), "cap43": ("cap", .43), "all60": ("ALL", .60),
        "all45": ("ALL", .45), "legRL40": ("RL", .40), "legRR35": ("RR", .35), "legFL10": ("FL", .10), "legFL15": ("FL", .15)}

KW = {"0.35": ("/c75", "all35", {("n","A"):7903,("0","A"):8103,("n","B"):7913,("0","B"):8113}),
      "0.50": ("/cd", "all50", {("n","A"):8601,("0","A"):8701,("n","B"):8611,("0","B"):8711}),
      "0.60": ("/cd", "all60", {("n","A"):8602,("0","A"):8702,("n","B"):8612,("0","B"):8712}),
      "0.75": ("/c74", "all75", {("n","A"):7703,("0","A"):7803,("n","B"):7713,("0","B"):7813})}
def falls(d):
    out = 0
    for s in ("s03", "s06"):
        p, a, idx = I.load(Path(d) / s)
        with np.load(Path(d) / s / "observations.npz") as z: ep = z["episode"]
        out += Q.falls_until(ep, idx, len(ep) - 1)
    return out
print("calibration walk falls (two speeds, 70 s each; nominal-level baseline is 2):")
for k, (root, pre, seeds) in KW.items():
    print("  K_p", k, {f"{c}{r}": falls(f"{root}/{pre}_{c}_{seeds[(c, r)]}") for c in "n0" for r in "AB"})
logs = []
for tdir in ("/l77", "/l78"):
    logs += [(n, c, recs) for n, c, recs in E.test_logs([Path(tdir)])]
for rep in "AB":
    one = np.ones(12)
    for k, (root, pre, seeds) in KW.items():
        Mo = {}
        for c in "n0":
            b75 = M.S75[(c, rep)]
            items = M.walk("/c75", f"nom_{c}_{b75+1}", (one, 1.0)) + M.walk("/c75", f"cap40_{c}_{b75+2}", (one, .4)) \
                + M.walk(root, f"{pre}_{c}_{seeds[(c, rep)]}", (np.full(12, float(k)), 1.0))
            Mo[c] = D.fit_applied(items)
        cls_ok, wrong, fa, errs = 0, 0, 0, {"cap": [], "K": []}
        bykind = {}
        for name, c, recs in logs:
            kind = name.split("_")[0]
            r = Q.sequential(*Mo[c], D.hypotheses(), recs)
            got = Q.cls(r["decision"])
            if kind == "nominal":
                fa += got != "none"; continue
            tc, t = TRUE[kind]
            if got == tc: cls_ok += 1
            elif got != "none": wrong += 1
            sz = T.stage2(*Mo[c], recs, tc)["size"]
            errs["cap" if tc == "cap" else "K"].append(sz - t)
            bykind.setdefault(f"{kind}_{c}", []).append(round(sz - t, 2))
        ce, ke = np.array(errs["cap"]), np.array(errs["K"])
        print(f"rep {rep} K_p {k}: false accept {fa}/12, class {cls_ok}/60, wrong class {wrong} | cap err mean {ce.mean():+.3f} "
              f"max|.| {abs(ce).max():.2f} within 0.06 {np.mean(abs(ce) <= 0.06):.2f} | K_p err mean {ke.mean():+.3f} "
              f"max|.| {abs(ke).max():.2f} within 0.15 {np.mean(abs(ke) <= 0.15):.2f}", flush=True)
        print("    ", {kk: v for kk, v in sorted(bykind.items())}, flush=True)
