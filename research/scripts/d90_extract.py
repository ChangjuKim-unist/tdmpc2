"""Design 90 (offline, no GPU): per-tick scores of existing Go1 identification logs, so that every shortened version of a log
can be evaluated without re-scoring.

For each log NAME_{cond}_{seed} (cap logs only) and calibration replicate (A, B; design-77 main calibration of the log's
condition), per speed (s03, s06) and scored tick (d71_identify.load):
  fine    J per tick for the design-78 fine cap grid (0.20..0.95, step 0.01), summed over joints, min over command delay 0/1
  coarse  J per tick for the design-71 hypotheses (class decision, design-72 rule)
  tick    index of the scored tick in the speed's log
and per log tick: walk (cumulative non-settling ticks), fall (cumulative walking falls), setfall (cumulative falls in the 0.5 s
settling phase after a reset).
D90_CAP40_S (optional): use only the first that many walking seconds per speed of the cap-0.4 calibration walk, the only
calibration walk that falls (nominal and all-joint K_p 0.75 stay whole).
Usage (simdist image): d90_extract.py C74 C75 OUT.npz LOGDIR:PATTERN[,PATTERN...] ..."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d70_pilot as P  # noqa: E402
import d71_identify as I  # noqa: E402
import d71_pilot as D  # noqa: E402
import d77_identify as M  # noqa: E402
import d78_identify as T  # noqa: E402


def tick_scores(rec, W, S, H):
    """d71_pilot.scores without the sum over ticks: (ticks, hypotheses)."""
    p, a, idx = rec
    q, v, y = p[idx, P.Q], p[idx, P.V], p[idx + 1, P.V]
    _, _, _, _, _, bn = P.features(p, a, idx, 0)
    w = W[np.arange(12)[None], bn]
    base = w[..., 1] * q + w[..., 2] * v + w[..., 3]
    out = np.zeros((len(idx), len(H)), np.float32)
    for i, (name, s, c) in enumerate(H):
        e = []
        for d in (0, 1):
            tau = np.clip(s * 25. * (.25 * a[idx - d] - q) - .5 * v, -23.7 * c, 23.7 * c)
            e.append(((y - (w[..., 0] * tau + base)) / S) ** 2)
        out[:, i] = np.minimum(*e).sum(1)
    return out


def model(c74, c75, cond, rep):
    """d77_identify.models(...)["main"], optionally with the cap-0.4 walk cut to its first D90_CAP40_S walking seconds per speed."""
    cut = os.environ.get("D90_CAP40_S")
    if cut is None:
        return M.models(c74, c75, cond, rep)["main"]
    b74, b75, one = M.S74[(cond, rep)], M.S75[(cond, rep)], np.ones(12)
    cap = []
    for (p, a, idx), setting in M.walk(c75, f"cap40_{cond}_{b75 + 2}", (one, 0.4)):
        with np.load(Path(c75) / f"cap40_{cond}_{b75 + 2}" / ("s03" if not cap else "s06") / "observations.npz") as o:
            walk = np.cumsum(~o["settling"].astype(bool))
        end = int(np.searchsorted(walk, round(float(cut) * 50)))  # log tick that completes the cut
        cap.append(((p, a, idx[idx < end]), setting))
    return D.fit_applied(M.walk(c75, f"nom_{cond}_{b75 + 1}", (one, 1.0)) + cap
                         + M.walk(c74, f"all75_{cond}_{b74 + 3}", (np.full(12, 0.75), 1.0)))


def main():
    c74, c75, out = (Path(x) for x in sys.argv[1:4])
    F, H = T.fine("cap"), D.hypotheses()
    models = {(c, r): model(c74, c75, c, r) for c in "n0" for r in "AB"}
    res = dict(fine_caps=np.array([h[2] for h in F]), coarse_names=np.array([h[0] for h in H]))
    for spec in sys.argv[4:]:
        root, pats = spec.split(":")
        for d in sorted({x for p in pats.split(",") for x in Path(root).glob(p) if x.is_dir()}):
            cond = d.name.split("_")[1]
            for s in ("s03", "s06"):
                with np.load(d / s / "observations.npz") as o:
                    st, f = o["settling"].astype(bool), o["fall_after"].astype(bool)
                rec, key = I.load(d / s), f"{d.name}/{s}"
                res[f"{key}/tick"] = rec[2].astype(np.int32)
                res[f"{key}/walk"] = np.cumsum(~st).astype(np.int32)
                res[f"{key}/fall"] = np.cumsum(f & ~st).astype(np.int32)
                res[f"{key}/setfall"] = np.cumsum(f & st).astype(np.int32)
                for r in "AB":
                    W, S = models[(cond, r)]
                    res[f"{key}/{r}/fine"] = tick_scores(rec, W, S, F)
                    res[f"{key}/{r}/coarse"] = tick_scores(rec, W, S, H)
            print(d.name, "done", flush=True)
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    main()
