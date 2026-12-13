"""Unregistered pilot (2026-12-14): joint-residual recovery score for the leg fault (FL K_p, identified gains from the design-62
guard), on the design-67 fault records and design-68 fault-free records of logs 36-41 (simulated records only). Joint model =
design-71 calibration fit (design 55 and 64 logs, true applied torque). Score per scored walking tick (count >= 29, as the
guard): sum over the identified leg's joints of min_d e_fault - min_d e_free, fault torque = g 25 (0.25 a - q) - 0.5 v;
faulty-looking when < -5. Result: every 950-tick segment separates (fault min / free max): log 36 0.241 / 0.051,
37 0.572 / 0.302, 38 0.612 / 0.287, 39 0.240 / 0.089, 40 0.563 / 0.300, 41 0.618 / 0.307.
Usage: d72_leg_pilot.py CALIB_ROOT RECORDS_ROOT EVAL_ROOT  (RECORDS_ROOT holds own67/LOG, own68free/LOG; EVAL_ROOT holds
eval/LOG/d68_irg_0/planner_eval.json)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d70_cusum as C  # noqa: E402
import d71_identify as I  # noqa: E402
import d71_pilot as D  # noqa: E402

CUT = 5.0


def rec_scores(W, Sd, d, g):
    with np.load(d / "observations.npz") as z:
        p, a, ep, st = z["proprio"], z["actions"], z["episode"], z["settling"]
    count, idx = 0, []
    for t in range(1, len(ep)):
        count = count + 1 if ((not st[t]) and ep[t] == ep[t - 1]) else 0
        if count >= 29:
            idx.append(t)
    t = np.asarray(idx)
    p0, p1 = p[t - 1].astype(float), p[t].astype(float)
    q, v, y = p0[:, C.Q], p0[:, C.V], p1[:, C.V]
    w = W[np.arange(12)[None], C.bins_of(p0)]
    base = w[..., 1] * q + w[..., 2] * v + w[..., 3]
    ef, eg = [], []
    for aa in (a[t - 1], a[t - 2]):
        tau, tg = 25. * (.25 * aa - q) - .5 * v, g * 25. * (.25 * aa - q) - .5 * v
        ef.append(((y - (w[..., 0] * tau + base)) / Sd) ** 2)
        eg.append(((y - (w[..., 0] * tg + base)) / Sd) ** 2)
    return np.where((g < 1)[None], np.minimum(*eg) - np.minimum(*ef), 0).sum(1)


def main():
    calib, records, ev = map(Path, sys.argv[1:4])
    W, Sd = D.fit_applied(I.calibration(calib))
    for log in range(36, 42):
        g = np.array(json.loads((ev / "eval" / str(log) / "d68_irg_0" / "planner_eval.json").read_text())["protocol"]["guard"]["guard_gains"])
        seg = lambda x: [(x[i:i + 950] < -CUT).mean() for i in range(0, len(x) - 949, 950)]  # noqa: E731
        F = [rec_scores(W, Sd, d, g) for d in sorted((records / "own67" / str(log)).iterdir())]
        G = [rec_scores(W, Sd, d, g) for d in sorted((records / "own68free" / str(log)).iterdir())]
        sf, sg = [r for x in F for r in seg(x)], [r for x in G for r in seg(x)]
        print(log, f"fault min {min(sf):.3f} free max {max(sg):.3f}")


if __name__ == "__main__":
    main()
