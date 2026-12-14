"""Design 76 analysis of the Go1 hardware session (current setup: host PD 500 Hz, cap always on, K_d 0.5).
ROOT holds one folder per condition with the episode files (*.hdf5, searched recursively, in name order = time order):
  nomA (calibration, Q1), cap40 (calibration), kp75 (calibration, optional: used when the folder exists),
  cap30 (test fault), kp50 (test fault), nomB (test, no fault).
Q1: R^2 (joint median) of the design-71 simulation calibration model on nomA.
Q2: joint model fitted on nomA + cap40 (+ kp75) with the known applied torque; design-72 sequential rule on cap30, kp50, nomB.
Q2b (secondary, registered): the same with the model fitted on nomA + cap40 only (no K_p change in the calibration).
Q3: cap-0.3 hypothesis step score (design-70 formula, CUT 5) with the real model; faulty-looking fraction of informative
    ticks per 250-tick block in cap30 vs nomB.
Usage: d76_hw_analysis.py ROOT CALIB OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d71_identify as I  # noqa: E402
import d71_pilot as D  # noqa: E402
import d72_identify as Q  # noqa: E402
import d73_noise as N  # noqa: E402

N.KD = 0.5  # current hardware damping (also the simulation value)


def episodes(folder):
    return [N.load_real(f) for f in sorted(Path(folder).rglob("*.hdf5"))]


def walk_items(eps, truth):
    return [((p, a, idx), truth) for p, a, idx, ok in eps if len(idx) > 0]


def r2(W, S, eps):
    E, Y = [], []
    for p, a, idx, ok in eps:
        if len(idx) == 0:
            continue
        q, v, y = p[idx, N.C.Q], p[idx, N.C.V], p[idx + 1, N.C.V]
        _, _, _, _, _, bn = D.P.features(p, a, idx, 0)
        w = W[np.arange(12)[None], bn]
        E.append(y - (w[..., 0] * (25. * (.25 * a[idx] - q) - N.KD * v) + w[..., 1] * q + w[..., 2] * v + w[..., 3]))
        Y.append(y)
    E, Y = np.concatenate(E), np.concatenate(Y)
    r = 1 - (E ** 2).mean(0) / Y.var(0)
    return float(np.median(r)), r.tolist()


def blocks(W, S, eps):
    out = []
    for p, a, idx, ok in eps:
        t = N.guard_ticks(ok)
        if len(t) < 250:
            continue
        info, faulty = N.cap_flags(W, S, 0.3, p, a, t)
        for s in range(0, len(t) - 249, 250):
            i = info[s:s + 250]
            out.append(float(faulty[s:s + 250][i].mean()) if i.any() else float("nan"))
    return out


def identify_walks(W, S, H, E, ktest):
    truth = {"cap30": "cap", ktest: "ALL", "nomB": "none"}
    q2 = {}
    for k, want in truth.items():
        recs = [(f"ep{i}", (p, a, idx), np.zeros(len(p), int)) for i, (p, a, idx, ok) in enumerate(E[k]) if len(idx) > 0]
        r = Q.sequential(W, S, H, recs)
        size_ok = (want == "none") or (want == "cap" and float(r["decision"][3:]) <= 0.351 if r["decision"].startswith("cap") else
                                       want == "ALL" and r["decision"] in ("ALL0.50", "ALL0.35"))
        r["ok"] = bool(Q.cls(r["decision"]) == want and size_ok and not r["undecided"])
        q2[k] = r
    return q2


def main():
    root, calib, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    ones = np.ones(12)
    ktest = "kp50"
    has75 = (root / "kp75").is_dir()
    E = {k: episodes(root / k) for k in ("nomA", "cap40", "cap30", ktest, "nomB") + (("kp75",) if has75 else ())}
    Ws, Ss = D.fit_applied(I.calibration(calib))
    q1 = r2(Ws, Ss, E["nomA"])
    H = D.hypotheses()
    base = walk_items(E["nomA"], (ones, 1.0)) + walk_items(E["cap40"], (ones, 0.4))
    W2, S2 = D.fit_applied(base)  # Q2b: no K_p walk in the calibration (the K_p test fault is a knob it never saw)
    if has75:
        W, S = D.fit_applied(base + walk_items(E["kp75"], (np.full(12, 0.75), 1.0)))
    else:
        W, S = W2, S2
    q2, q2b = identify_walks(W, S, H, E, ktest), identify_walks(W2, S2, H, E, ktest)
    b30, bnom = blocks(W, S, E["cap30"]), blocks(W, S, E["nomB"])
    q3 = dict(cap30=b30, nomB=bnom, passed=bool(b30 and bnom and np.nanmin(b30) > np.nanmax(bnom)))
    res = dict(kp75_used=has75, Q1=dict(r2_median=q1[0], r2_joint=q1[1], usable=q1[0] >= 0.34),
               Q2=dict(passed=all(v["ok"] for v in q2.values()), walks=q2, r2_real_model_nomB=r2(W, S, E["nomB"])[0]),
               Q2b=dict(passed=all(v["ok"] for v in q2b.values()), walks=q2b),
               Q3=q3, ticks={k: int(sum(len(e[2]) for e in v)) for k, v in E.items()})
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: (v if k not in ("Q2", "Q2b") else {kk: (vv if kk != "walks" else {w: (x["decision"], x["ok"], x["ticks"]) for w, x in vv.items()}) for kk, vv in v.items()}) for k, v in res.items() if k != "Q3"}, default=float))
    print("Q3 passed", q3["passed"], "cap30 min", np.nanmin(b30) if b30 else None, "nomB max", np.nanmax(bnom) if bnom else None)


if __name__ == "__main__":
    main()
