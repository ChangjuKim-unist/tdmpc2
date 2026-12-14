"""Unregistered diagnostic (design 78 rule 3): source of the size bias. For the cap and K_p logs of designs 77 and 78, the
stage-2 fine-grid size (true class given) under several calibration sets, replicate A."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/run/scripts")
import d71_identify as I, d71_pilot as D, d75_identify as E, d77_identify as M, d78_identify as T

TRUE = {"cap33": ("cap", .33), "cap48": ("cap", .48), "cap37": ("cap", .37), "cap43": ("cap", .43), "all60": ("ALL", .60),
        "all45": ("ALL", .45), "legRL40": ("RL", .40), "legRR35": ("RR", .35), "legFL10": ("FL", .10), "legFL15": ("FL", .15)}
def sets(cond, rep="A"):
    one = np.ones(12); b74, b75 = M.S74[(cond, rep)], M.S75[(cond, rep)]
    nom = M.walk("/c75", f"nom_{cond}_{b75+1}", (one, 1.0)); cap = M.walk("/c75", f"cap40_{cond}_{b75+2}", (one, .4))
    a35 = M.walk("/c75", f"all35_{cond}_{b75+3}", (np.full(12, .35), 1.0)); a75 = M.walk("/c74", f"all75_{cond}_{b74+3}", (np.full(12, .75), 1.0))
    nom74 = M.walk("/c74", f"nom_{cond}_{b74+1}", (one, 1.0)); cap60 = M.walk("/c74", f"cap60_{cond}_{b74+2}", (one, .6))
    return {"main": nom + cap + a75, "nomcap": nom + cap, "d75": nom + cap + a35, "d74": nom74 + cap60 + a75,
            "all4": nom + cap + a35 + a75 + nom74 + cap60}
models = {c: {k: D.fit_applied(v) for k, v in sets(c).items()} for c in "n0"}
models_large = D.fit_applied(I.calibration("/calib"))
print("set order:", list(models["n"]) + ["large"])
for tdir in ("/l77", "/l78"):
    for name, cond, recs in E.test_logs([Path(tdir)]):
        kind = name.split("_")[0]
        if kind not in TRUE: continue
        cls, t = TRUE[kind]
        row = [T.stage2(*models[cond][k], recs, cls)["size"] for k in models[cond]] + [T.stage2(*models_large, recs, cls)["size"]]
        print(f"{name:16s} true {t:.2f} | " + " ".join(f"{x:.2f}" for x in row), flush=True)
