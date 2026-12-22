"""Design 110: fall-precursor classifier on proprioceptive windows (numpy only).
Features at control tick t (walking ticks; window = the last 10 ticks of the same episode): tilt from projected gravity (deg; value at t
and window max), gravity x and y at t, |angular velocity x,y| (at t and window max), angular velocity z, linear velocity z and x at t,
mean |joint velocity| at t. Label: a walking fall (fall_after on a walking tick) within the next 25 ticks of the same episode.
Logistic regression (standardised features, class-balanced weights, L2 1e-3, 3000 full-batch gradient steps, seed-free).
  fit   OUT.json ROOT...           : train on the student logs ROOT/logs/{none,legFL0,legRR0,pcap*}_* (both slots)
  score MODEL.json ROOT OUT.npz    : probability per control tick for every slot of every finished log under ROOT/logs
                                     (keys LOG/SLOT; settling ticks get 0)
Usage (simdist image): d110_precursor.py fit|score ..."""
import glob
import json
import os
import sys

import numpy as np

WIN, HORIZON = 10, 25
NAMES = ["tilt", "tilt_max", "gx", "gy", "wxy", "wxy_max", "wz", "vz", "vx", "jv"]
GROUPS = ("none_", "legFL0_", "legRR0_", "pcap")


def features(z):
    p = z["proprio"].astype(np.float64)
    walk = ~z["settling"]
    ep = z["episode"]
    g = p[:, 6:9] / np.maximum(np.linalg.norm(p[:, 6:9], axis=1, keepdims=True), 1e-9)
    tilt = np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1)))
    wxy = np.hypot(p[:, 3], p[:, 4])
    n = len(p)
    start = np.zeros(n, int)
    for i in range(1, n):
        start[i] = start[i - 1] if ep[i] == ep[i - 1] else i
    tmax, wmax = tilt.copy(), wxy.copy()
    for k in range(1, WIN):
        j = np.arange(n) - k
        ok = j >= start
        jj = np.where(ok, j, np.arange(n))
        tmax = np.maximum(tmax, tilt[jj])
        wmax = np.maximum(wmax, wxy[jj])
    X = np.stack([tilt, tmax, g[:, 0], g[:, 1], wxy, wmax, p[:, 5], p[:, 2], p[:, 0], np.abs(p[:, 21:33]).mean(1)], 1)
    return X, walk, ep


def labels(z, walk, ep):
    fa = z["fall_after"] & walk
    n = len(fa)
    y = np.zeros(n, bool)
    for f in np.nonzero(fa)[0]:
        lo = max(0, f - HORIZON + 1)
        idx = np.arange(lo, f + 1)
        y[idx[ep[idx] == ep[f]]] = True
    return y


def slots(root):
    for d in sorted(glob.glob(f"{root}/logs/*")):
        name = os.path.basename(d)
        if not os.path.isfile(f"{d}/finished.txt"):
            continue
        for sp in ("s03", "s06"):
            p = f"{d}/{sp}/observations.npz"
            if os.path.isfile(p):
                yield name, sp, p


def fit(out, roots):
    Xs, ys = [], []
    for root in roots:
        for name, sp, p in slots(root):
            if not name.startswith(GROUPS):
                continue
            z = np.load(p)
            X, walk, ep = features(z)
            y = labels(z, walk, ep)
            Xs.append(X[walk]); ys.append(y[walk])
    X, y = np.concatenate(Xs), np.concatenate(ys).astype(np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xn = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    wpos = 0.5 / max(y.mean(), 1e-9)
    wneg = 0.5 / max(1 - y.mean(), 1e-9)
    sw = np.where(y > 0, wpos, wneg) / len(y)
    b = np.zeros(Xn.shape[1])
    for _ in range(3000):
        q = 1 / (1 + np.exp(-Xn @ b))
        grad = Xn.T @ (sw * (q - y)) + 1e-3 * np.r_[b[:-1], 0]
        b -= 1.0 * grad
    q = 1 / (1 + np.exp(-Xn @ b))
    json.dump(dict(names=NAMES, mu=mu.tolist(), sd=sd.tolist(), coef=b.tolist(), win=WIN, horizon=HORIZON,
                   ticks=int(len(y)), positives=int(y.sum())), open(out, "w"), indent=1)
    print(f"D110 precursor fit on {len(y)} walking ticks ({int(y.sum())} positive) from {roots}; "
          f"train mean prob positive {q[y > 0].mean():.3f} negative {q[y == 0].mean():.3f}")


def score(model, root, out):
    M = json.load(open(model))
    mu, sd, b = (np.array(M[k]) for k in ("mu", "sd", "coef"))
    res = {}
    for name, sp, p in slots(root):
        z = np.load(p)
        X, walk, _ = features(z)
        q = 1 / (1 + np.exp(-(np.hstack([(X - mu) / sd, np.ones((len(X), 1))]) @ b)))
        res[f"{name}/{sp}"] = np.where(walk, q, 0.0).astype(np.float32)
    np.savez_compressed(out, **res)
    print(f"D110 precursor scored {len(res)} slots under {root}")


def main():
    if sys.argv[1] == "fit":
        fit(sys.argv[2], sys.argv[3:])
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[4])


if __name__ == "__main__":
    main()
