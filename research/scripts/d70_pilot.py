"""Pre-registration pilot for a swing-leg joint residual recovery score (cap fault; simulated records only, no evaluation data).

Question: does a joint-level score taken only while a leg is in swing separate the cap-fault records (design 67, own67) from
the fault-free records (design 68, own68free), both recorded under nuisance domain randomization (friction, trunk mass,
command delay), better than the world-model loss score used by designs 42-69?

Score per walking tick:
  * swing legs from the gait clock in the observation (cos_sin_phase, period 0.5 s, trot bias FR/RL 0, FL/RR 0.5,
    desired swing when frac(phase / 2 pi + 0.5 + bias) >= 0.5); only the middle of swing (0.6 <= frac < 0.95) is used.
  * PD torque the actuator was asked for: tau = 25 (0.25 a - q) - 0.5 v (the deployed guard's formula).
  * per joint and swing-phase bin, a linear model v[t+1] = w . [tau, q, v, 1] fitted on fault-free records of the other
    five logs (leave-one-log-out, so the held-out log's records never enter the fit).
  * two hypotheses: free (applied torque = tau) and fault (applied torque = clip(tau, +-23.7 cap_hat)); each takes the
    better of command delay 0 or 1 tick. Score = sum over swing joints where the cap binds of
    (e_fault^2 - e_free^2) / sigma_j^2 (positive = looks fault-free, as the world-model score).
  * ticks without a binding swing joint carry no evidence (score 0, drift not applied), as the "informative" variant in
    the design-69 pilot.
Separation is judged with the design-69 pilot measures (analyse(): mean gap / sd, 250-tick block overlap, leave-one-record-
out CUSUM false trips and detection over the full record and over 950-tick segments).
Usage: d70_pilot.py RECORDS_ROOT EVAL_ROOT OUT.json   (RECORDS_ROOT holds cap_own67/LOG, cap_own68free/LOG; EVAL_ROOT holds
eval/LOG/d68_irg_0/planner_eval.json for the identified cap)."""
import json
import sys
from pathlib import Path

import numpy as np

T = 950
Q, V, PH = slice(9, 21), slice(21, 33), slice(33, 35)
BIAS = np.array([0.0, 0.5, 0.5, 0.0])  # FR, FL, RR, RL (joint order FR, FL, RR, RL x hip, thigh, calf)
BINS = 4
WINDOW = (0.6, 0.95)  # swing middle; (0.0, 1.0) = every phase (stance included), diagnostic only
CUT = 5.0  # binary score: a tick looks faulty when its residual score < -CUT
LOGS = range(24, 30)


def load(directory):
    with np.load(directory / "observations.npz") as d:
        p, a, ep, st = d["proprio"].astype(np.float64), d["actions"].astype(np.float64), d["episode"], d["settling"]
        fall = d["fall_after"]
    active = np.zeros(len(ep), bool)
    active[1:] = (~st[1:]) & (ep[1:] == ep[:-1])
    count, valid = 0, []
    for t in range(1, len(ep) - 1):
        count = count + 1 if active[t] else 0
        if count >= 29 and active[t + 1] and not fall[t]:
            valid.append(t)
    return p, a, np.asarray(valid)


def features(p, a, idx, shift):
    """Per tick t in idx: tau (12) from a[t + shift - d] for delay d in (0, 1), q, v, target v[t+1], swing bin per leg."""
    q, v = p[idx, Q], p[idx, V]
    taus = [25. * (.25 * a[idx + shift - d] - q) - .5 * v for d in (0, 1)]
    phase = np.arctan2(p[idx, PH][:, 1], p[idx, PH][:, 0])
    frac = np.remainder(phase[:, None] / (2 * np.pi) + 0.5 + BIAS[None], 1.0)  # (n, 4)
    lo, hi = WINDOW
    swing = (frac >= lo) & (frac < hi)
    b = np.clip(((frac - lo) / (hi - lo) * BINS).astype(int), 0, BINS - 1)
    leg_swing = np.repeat(swing, 3, axis=1)  # (n, 12)
    leg_bin = np.repeat(b, 3, axis=1)
    return taus, q, v, p[idx + 1, V], leg_swing, leg_bin


def fit(recs, shift):
    """Least squares per (joint, bin) on fault-free records, delay chosen per tick by the smaller residual is not possible
    before a fit, so the fit uses delay 0 and delay 1 rows both (the record mixes both delays)."""
    W, S = np.zeros((12, BINS, 4)), np.ones(12)
    rows = {(j, k): ([], []) for j in range(12) for k in range(BINS)}
    for p, a, idx in recs:
        taus, q, v, y, sw, bn = features(p, a, idx, shift)
        for j in range(12):
            m = sw[:, j]
            for k in range(BINS):
                mk = m & (bn[:, j] == k)
                X = np.stack([taus[0][mk, j], q[mk, j], v[mk, j], np.ones(mk.sum())], 1)
                rows[(j, k)][0].append(X)
                rows[(j, k)][1].append(y[mk, j])
    res = [[] for _ in range(12)]
    for (j, k), (xs, ys) in rows.items():
        X, y = np.concatenate(xs), np.concatenate(ys)
        W[j, k] = np.linalg.lstsq(X, y, rcond=None)[0]
        res[j].append(y - X @ W[j, k])
    for j in range(12):
        S[j] = np.concatenate(res[j]).std()
    return W, S


def r2(recs, shift):
    W, S = fit(recs, shift)
    out = []
    for p, a, idx in recs:
        taus, q, v, y, sw, bn = features(p, a, idx, shift)
        for j in range(12):
            m = sw[:, j]
            X = np.stack([taus[0][m, j], q[m, j], v[m, j], np.ones(m.sum())], 1)
            pred = np.einsum("nf,nf->n", X, W[j, bn[m, j]])
            out.append(1 - ((y[m, j] - pred) ** 2).mean() / y[m, j].var())
    return float(np.mean(out))


def score(rec, W, S, cap, shift):
    p, a, idx = rec
    taus, q, v, y, sw, bn = features(p, a, idx, shift)
    lim = 23.7 * cap
    e_free, e_fault, bind = [], [], np.zeros_like(sw)
    for d in (0, 1):
        tf, tc = taus[d], np.clip(taus[d], -lim, lim)
        w = W[np.arange(12)[None], bn]  # (n, 12, 4)
        base = w[..., 1] * q + w[..., 2] * v + w[..., 3]
        e_free.append(((y - (w[..., 0] * tf + base)) / S) ** 2)
        e_fault.append(((y - (w[..., 0] * tc + base)) / S) ** 2)
        bind |= np.abs(tf) > lim
    m = sw & bind
    e1, e0 = np.minimum(*e_fault), np.minimum(*e_free)
    s = np.where(m, e1 - e0, 0.0).sum(1)
    return s, m.any(1).astype(np.float64), float(m.any(1).mean()), float(bind[sw].mean()) if sw.any() else 0.0


def cusum_top(x, drift_vec):
    s, top = 0.0, 0.0
    for v, dv in zip(x, drift_vec):
        s = max(0.0, s + v - dv)
        top = max(top, s)
    return top


def segments(x, width=T):
    return [x[i:i + width] for i in range(0, len(x) - width + 1, width)]


def analyse(fault, free, names, finfo, ginfo):
    cf, cg = np.concatenate(fault), np.concatenate(free)
    mf, mg = np.concatenate(finfo) > 0, np.concatenate(ginfo) > 0
    mu1, mu0 = cf[mf].mean(), cg[mg].mean()
    d = 0.5 * (mu1 + mu0)
    fault_d = [i * d for i in finfo]
    free_d = [i * d for i in ginfo]
    res = dict(mu_fault=mu1, mu_free=mu0, gap_sd=(mu0 - mu1) / cf[mf].std(), info_fault=float(mf.mean()),
               info_free=float(mg.mean()),
               block_overlap=float(np.mean([(b - bd).mean() > 0 for x, xd in zip(fault, fault_d)
                                            for b, bd in zip(segments(x, 250), segments(xd, 250))])))
    for horizon in ("full", "T"):
        trips, detect = [], []
        for i in range(len(fault)):
            others = [(x, xd) for j, (x, xd) in enumerate(zip(fault, fault_d)) if j != i] or list(zip(fault, fault_d))
            pool = others if horizon == "full" else [(s, sd) for x, xd in others for s, sd in zip(segments(x), segments(xd))]
            h = max(cusum_top(x, xd) for x, xd in pool)
            trips += [cusum_top(s, sd) > h for s, sd in zip(segments(fault[i]), segments(fault_d[i]))]
            speed = names[i]
            detect += [cusum_top(s, sd) > h for x, xd, n in zip(free, free_d, names) if n == speed
                       for s, sd in zip(segments(x), segments(xd))]
        res[horizon] = dict(false_trip=float(np.mean(trips)), detect=float(np.mean(detect)), n_fault=len(trips),
                            n_free=len(detect))
    return res


def main():
    global WINDOW, CUT
    root, ev, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if len(sys.argv) > 4:
        WINDOW = (0.0, 1.0) if sys.argv[4] == "all" else WINDOW
    if len(sys.argv) > 5:
        CUT = float(sys.argv[5])
    fault = {log: [load(root / "cap_own67" / str(log) / s) for s in ("s03", "s06")] for log in LOGS}
    free = {log: [load(root / "cap_own68free" / str(log) / s) for s in ("s03", "s06")] for log in LOGS}
    allfree = [r for log in LOGS for r in free[log]]
    align = {s: r2(allfree, s) for s in (-1, 0, 1)}
    shift = max(align, key=align.get)
    print("alignment R^2 by action shift", align, "-> shift", shift, flush=True)
    report = dict(alignment=align, shift=shift)
    for log in LOGS:
        cap = json.loads((ev / "eval" / str(log) / "d68_irg_0" / "planner_eval.json").read_text())["protocol"]["guard"]["guard_cap"]
        W, S = fit([r for l2 in LOGS if l2 != log for r in free[l2]], shift)
        sf = [score(r, W, S, cap, shift) for r in fault[log]]
        sg = [score(r, W, S, cap, shift) for r in free[log]]
        res = analyse([x[0] for x in sf], [x[0] for x in sg], ["s03", "s06"], [x[1] for x in sf], [x[1] for x in sg])
        binf = [np.where(x[1] > 0, -(x[0] < -CUT).astype(float), 0.0) for x in sf]
        bing = [np.where(x[1] > 0, -(x[0] < -CUT).astype(float), 0.0) for x in sg]
        res["binary"] = analyse(binf, bing, ["s03", "s06"], [x[1] for x in sf], [x[1] for x in sg])
        res.update(cap=cap, swing_bind_fault=[x[3] for x in sf], swing_bind_free=[x[3] for x in sg])
        report[f"cap_{log}"] = res
        print(f"cap_{log} cap {cap:.3f} gap_sd {res['gap_sd']:.2f} overlap {res['block_overlap']:.2f} "
              f"info f/free {res['info_fault']:.2f}/{res['info_free']:.2f} "
              f"full ft {res['full']['false_trip']:.2f} det {res['full']['detect']:.2f} "
              f"T ft {res['T']['false_trip']:.2f} det {res['T']['detect']:.2f} "
              f"mu {res['mu_fault']:+.3f}/{res['mu_free']:+.3f}", flush=True)
        rb = res["binary"]
        print(f"   binary(<-{CUT:g}) faulty-tick rate f/free {-rb['mu_fault']:.3f}/{-rb['mu_free']:.3f} gap_sd {rb['gap_sd']:.2f} "
              f"overlap {rb['block_overlap']:.2f} full ft {rb['full']['false_trip']:.2f} det {rb['full']['detect']:.2f} "
              f"T ft {rb['T']['false_trip']:.2f} det {rb['T']['detect']:.2f}", flush=True)
    out.write_text(json.dumps(report, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
