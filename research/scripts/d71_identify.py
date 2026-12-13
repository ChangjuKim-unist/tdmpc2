"""Design 70/71 joint-residual identification of a Go1 log (two speeds, s03 and s06), registered rule of design 71.

Joint model: per joint and gait-phase bin (4 bins over the leg's clock), v[t+1] = w . [tau_applied, q, v, 1], fitted by least
squares on simulation calibration logs without nuisance using the true applied torque of their known condition
(design 55 FL K_p calib_FLKKK_*, design 64 all-joint K_p calib_ALLKKK_*; the design-49 cal_* folders hold no observations,
so the torque cap enters only through the physical hypothesis, as in the pilot).
Hypotheses (d71_pilot.hypotheses): none; cap 0.30..0.90 (0.05 steps); K_p 0, 0.25, 0.5, 0.75 on one leg (FR, FL, RR, RL);
K_p 0.2, 0.35, 0.5, 0.75 on all joints. tau = clip(k_j 25 (0.25 a - q) - 0.5 v, +-23.7 c).
Scored ticks: t inside an episode with at least 3 consecutive non-settling ticks ending at t and t+1 in the same episode
(fall-heavy logs keep their short episodes). J(h) = sum over scored ticks and joints of min over command delay d in {0, 1} of
the normalized squared residual.
Decision: best = argmin J; a fault is accepted iff best != none and J(best) / J(none) < 0.98; otherwise "none".
Main analysis: the first 250 scored ticks of each speed (about 5 s of walking each); secondary: every scored tick.
Usage: d71_identify.py CALIB_ROOT LOGS_DIR OUT.json  (CALIB_ROOT holds d49/cal_*, d55/calib_*, d64/calib_* with s03, s06)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d70_pilot as P  # noqa: E402
import d71_pilot as D  # noqa: E402

P.WINDOW = (0.0, 1.0)
MAIN_TICKS = 250
ACCEPT = 0.98


def load(directory):
    with np.load(Path(directory) / "observations.npz") as d:
        p, a, ep, st = d["proprio"].astype(np.float64), d["actions"].astype(np.float64), d["episode"], d["settling"]
    active = np.zeros(len(ep), bool)
    active[1:] = (~st[1:]) & (ep[1:] == ep[:-1])
    count, valid = 0, []
    for t in range(1, len(ep) - 1):
        count = count + 1 if active[t] else 0
        if count >= 3 and active[t + 1]:
            valid.append(t)
    return p, a, np.asarray(valid, int)


def calibration(root):
    items = []
    for folder in ("d49", "d55", "d64"):
        for d in sorted((Path(root) / folder).glob("cal*")):
            truth = D.truth_of(f"{folder}/{d.name}")
            if truth is None:
                continue
            for s in ("s03", "s06"):
                if (d / s / "observations.npz").exists():
                    items.append((load(d / s), truth))
    return items


def identify(W, S, H, recs, limit):
    J, n = {}, 0
    for p, a, idx in recs:
        ii = idx if limit is None else idx[:limit]
        n += len(ii)
        if len(ii) == 0:
            continue
        for k, v in D.scores((p, a, ii), W, S, H).items():
            J[k] = J.get(k, 0.0) + v
    if not J:
        return dict(decision=None, ticks=0)
    order = sorted(J, key=J.get)
    best, ratio = order[0], J[order[0]] / J["none"]
    return dict(decision=best if (best != "none" and ratio < ACCEPT) else "none", best=best, ratio=ratio,
                second=order[1], ratio_second=J[order[1]] / J["none"], ticks=n)


def main():
    calib_root, logs_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    W, S = D.fit_applied(calibration(calib_root))
    H = D.hypotheses()
    report = {}
    for d in sorted(x for x in logs_dir.iterdir() if x.is_dir()):
        recs = [load(d / s) for s in ("s03", "s06") if (d / s / "observations.npz").exists()]
        if not recs:
            continue
        row = dict(main=identify(W, S, H, recs, MAIN_TICKS), full=identify(W, S, H, recs, None),
                   speeds=[s for s in ("s03", "s06") if (d / s / "observations.npz").exists()],
                   truth=(d / "truth.txt").read_text().strip() if (d / "truth.txt").exists() else None)
        report[d.name] = row
        m, f = row["main"], row["full"]
        print(f"{d.name:22s} main {m['decision']} (best {m.get('best')} {m.get('ratio', float('nan')):.3f}, {m['ticks']} ticks) "
              f"| full {f['decision']} ({f.get('ratio', float('nan')):.3f}, {f['ticks']} ticks)", flush=True)
    out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
