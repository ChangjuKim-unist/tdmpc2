"""Pre-registration pilot (simulated identification logs only, no evaluation): can the design-70 joint-level residual model
identify the fault class and size, including "no fault" under nuisances, where the frozen world-model identification
fails (design 66: K_p identification accepted all fault-free logs as an RR-leg fault, loss ratio 0.96-0.98, a bias as large
as the real leg signal)?

Joint model: as design 70 (per joint and gait-phase bin, v[t+1] = w . [tau_applied, q, v, 1]), fitted on fault-free logs
without nuisance (design 55 FL k = 1, design 64 ALL k = 1, design 46/49 cap 1.0 calibration logs), leave-one-log-out for the
fault-free logs themselves. Variant "student": fitted on the design-68 fault-free student records under nuisance DR.
Hypotheses (applied torque per joint): none; torque cap c in {0.3, 0.35, ..., 0.9} on all joints; K_p scale k in
{0, 0.25, 0.5, 0.75} on one leg (FR, FL, RR, RL); K_p scale k in {0.2, 0.35, 0.5, 0.75} on all joints.
  tau = clip(k_j 25 (0.25 a - q) - 0.5 v, +-23.7 c)
Per log: J(h) = sum over valid ticks and joints of min over command delay d in {0, 1} of the normalized squared residual.
Reported: best hypothesis, ratio J(best) / J(none), runner-up. Usage: d71_pilot.py LOGS_ROOT STUDENT_FREE_ROOT OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d70_pilot as P  # noqa: E402

P.WINDOW = (0.0, 1.0)
LEGS = ("FR", "FL", "RR", "RL")


def hypotheses():
    H = [("none", np.ones(12), 1.0)]
    for c in np.round(np.arange(0.30, 0.91, 0.05), 2):
        H.append((f"cap{c:.2f}", np.ones(12), float(c)))
    for i, leg in enumerate(LEGS):
        for k in (0.0, 0.25, 0.5, 0.75):
            s = np.ones(12)
            s[3 * i:3 * i + 3] = k
            H.append((f"{leg}{k:.2f}", s, 1.0))
    for k in (0.2, 0.35, 0.5, 0.75):
        H.append((f"ALL{k:.2f}", np.full(12, k), 1.0))
    return H


def scores(rec, W, S, H):
    p, a, idx = rec
    q, v, y = p[idx, P.Q], p[idx, P.V], p[idx + 1, P.V]
    taus, _, _, _, _, bn = P.features(p, a, idx, 0)  # bins over every phase
    w = W[np.arange(12)[None], bn]
    base = w[..., 1] * q + w[..., 2] * v + w[..., 3]
    out = {}
    for name, s, c in H:
        e = []
        for d in (0, 1):
            act = a[idx - d]
            tau = np.clip(s * 25. * (.25 * act - q) - .5 * v, -23.7 * c, 23.7 * c)
            e.append(((y - (w[..., 0] * tau + base)) / S) ** 2)
        out[name] = float(np.minimum(*e).sum())
    return out


def logs(root):
    """(name, truth, record) for every identification log with s03/s06 observations."""
    found = []
    for d in sorted(Path(root).glob("*/*")):
        if not d.is_dir():
            continue
        recs = [P.load(d / s) for s in ("s03", "s06") if (d / s / "observations.npz").exists()]
        recs = [r for r in recs if len(r[2]) > 500]
        if not recs:
            continue
        truth = (d / "truth.txt").read_text().strip() if (d / "truth.txt").exists() else d.name
        found.append((f"{d.parent.name}/{d.name}", truth, recs))
    return found


def truth_of(name):
    """(K_p scale per joint, cap) of a simulation log without nuisance, or None (d66 logs, unknown)."""
    folder, n = name.split("/")
    sc = np.ones(12)
    if folder == "d66":
        return None
    if n.startswith("calib_FL"):
        sc[3:6] = int(n[8:11]) / 100
        return sc, 1.0
    if n.startswith("calib_ALL"):
        return np.full(12, int(n[9:12]) / 100), 1.0
    if n.startswith("cal_"):
        return sc, int(n[4:7]) / 100
    if folder in ("d54", "d55") and n.startswith("test_"):
        sc[3:6] = 0.0
        return sc, 1.0
    if folder == "d64" and n.startswith("test_"):
        return np.full(12, 0.35), 1.0
    if folder == "d49" and n.startswith("test_"):
        return sc, 0.3
    return None


def fit_applied(items):
    """Joint model fitted with the true applied torque (known simulation condition), every phase, 4 bins."""
    rows = {(j, k): ([], []) for j in range(12) for k in range(P.BINS)}
    for (p, a, idx), (sc, cap) in items:
        q, v, y = p[idx, P.Q], p[idx, P.V], p[idx + 1, P.V]
        _, _, _, _, _, bn = P.features(p, a, idx, 0)
        tau = np.clip(sc * 25. * (.25 * a[idx] - q) - .5 * v, -23.7 * cap, 23.7 * cap)
        for j in range(12):
            for k in range(P.BINS):
                m = bn[:, j] == k
                rows[(j, k)][0].append(np.stack([tau[m, j], q[m, j], v[m, j], np.ones(m.sum())], 1))
                rows[(j, k)][1].append(y[m, j])
    W, S, res = np.zeros((12, P.BINS, 4)), np.ones(12), [[] for _ in range(12)]
    for (j, k), (xs, ys) in rows.items():
        X, y = np.concatenate(xs), np.concatenate(ys)
        W[j, k] = np.linalg.lstsq(X, y, rcond=None)[0]
        res[j].append(y - X @ W[j, k])
    for j in range(12):
        S[j] = np.concatenate(res[j]).std()
    return W, S


def is_free(name):
    n = name.split("/")[1]
    return n.startswith(("calib_FL100", "calib_ALL100", "cal_100", "nominal"))


def main():
    root, student_root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    H = hypotheses()
    all_logs = logs(root)
    free_fit = [(n, recs) for n, t, recs in all_logs if is_free(n) and not n.startswith("d66/")]
    student = [P.load(student_root / str(log) / s) for log in range(24, 30) for s in ("s03", "s06")]
    Ws, Ss = P.fit(student, 0)
    report = {}
    for name, truth, recs in all_logs:
        fit_recs = [r for n, rs in free_fit if n != name for r in rs]
        W, S = P.fit(fit_recs, 0)
        calib = [(r, truth_of(n)) for n, t, rs in all_logs if n != name and truth_of(n) is not None
                 and n.split("/")[1].startswith(("calib_", "cal_")) for r in rs]
        Wc, Sc = fit_applied(calib)
        row = {}
        for variant, (w, s) in (("mppi", (W, S)), ("student", (Ws, Ss)), ("calib", (Wc, Sc))):
            J = {}
            for r in recs:
                for k, val in scores(r, w, s, H).items():
                    J[k] = J.get(k, 0.0) + val
            order = sorted(J, key=J.get)
            row[variant] = dict(best=order[0], ratio=J[order[0]] / J["none"], second=order[1],
                                ratio_second=J[order[1]] / J["none"], none_rank=order.index("none"))
        report[name] = dict(truth=truth, **row)
        m, st, c = row["mppi"], row["student"], row["calib"]
        print(f"{name:22s} {truth[:12]:12s} | mppi {m['best']:9s} {m['ratio']:.3f} | student {st['best']:9s} {st['ratio']:.3f} "
              f"| calib {c['best']:9s} {c['ratio']:.3f} (2nd {c['second']} {c['ratio_second']:.3f})", flush=True)
    out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
