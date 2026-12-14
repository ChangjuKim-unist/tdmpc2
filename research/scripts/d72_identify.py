"""Design 72 sequential joint-residual identification of a Go1 log (registered rule; pilot d72_seq_pilot.py).

Joint model, hypotheses and per-tick score: design 71 (d71_identify / d71_pilot; calibration logs of designs 55 and 64 with
the true applied torque; hypotheses none, cap 0.30..0.90, one-leg K_p 0..0.75, all-joint K_p 0.2..0.75; min over command
delay 0 or 1; scored ticks = at least 3 consecutive walking ticks, as design 71).
Order: the scored ticks of the 0.3 m/s collection, then those of the 0.6 m/s collection (collection order).
Every 50 scored ticks, with n ticks so far and J(h) the sum of scores over them:
  * accept fault best = argmin J when best != none, J(best)/J(none) < 0.98, n >= 150, and the best hypothesis of every
    other class (none, cap, ALL, FR, FL, RR, RL) has J >= 1.05 J(best);
  * otherwise decide "none" when n >= 250 and J(best)/J(none) >= 0.98 (best = none gives ratio 1);
  * otherwise continue. Undecided at the end of the log: the design-71 rule on every scored tick ("undecided" flag).
Reported per log: decision, ticks to decision, speed of the decision, falls (episode changes after the first scored tick)
up to the decision tick.  Usage: d72_identify.py CALIB_ROOT LOGS_DIR OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d71_identify as I  # noqa: E402
import d71_pilot as D  # noqa: E402

BLOCK, MIN_FAULT, MIN_NONE, MARGIN, ACCEPT = 50, 150, 250, 1.05, 0.98


def cls(h):
    return "none" if h == "none" else ("cap" if h.startswith("cap") else ("ALL" if h.startswith("ALL") else h[:2]))


def falls_until(ep, idx, stop):
    """Episode changes between the first scored tick and tick stop (falls; the reset before walking is not counted)."""
    if len(idx) == 0:
        return 0
    seg = ep[idx[0]:stop + 1]
    return int((seg[1:] != seg[:-1]).sum())


def sequential(W, S, H, recs):
    names = [h[0] for h in H]
    blocks = []  # (J vector, speed, last tick index in that speed's log)
    for speed, (p, a, idx), ep in recs:
        for s in range(0, len(idx), BLOCK):
            ii = idx[s:s + BLOCK]
            J = D.scores((p, a, ii), W, S, H)
            blocks.append((np.array([J[n] for n in names]), speed, int(ii[-1]), len(ii)))
    cum, n, dec = np.zeros(len(H)), 0, None
    none = names.index("none")
    for J, speed, last, k in blocks:
        cum, n = cum + J, n + k
        b = int(np.argmin(cum))
        ratio = cum[b] / cum[none]
        if names[b] != "none" and ratio < ACCEPT and n >= MIN_FAULT:
            other = min(cum[i] for i in range(len(H)) if cls(names[i]) != cls(names[b]))
            if other / cum[b] >= MARGIN:
                dec = dict(decision=names[b], ratio=float(ratio), margin=float(other / cum[b]), undecided=False)
        elif n >= MIN_NONE and ratio >= ACCEPT:
            dec = dict(decision="none", ratio=float(ratio), undecided=False)
        if dec:
            dec.update(ticks=n, speed=speed, last=last)
            break
    if dec is None:
        b = int(np.argmin(cum))
        ratio = cum[b] / cum[none]
        dec = dict(decision=names[b] if (names[b] != "none" and ratio < ACCEPT) else "none", ratio=float(ratio),
                   undecided=True, ticks=n, speed=blocks[-1][1] if blocks else None, last=blocks[-1][2] if blocks else None)
    falls = 0
    for speed, (p, a, idx), ep in recs:
        if speed == dec["speed"]:
            falls += falls_until(ep, idx, dec["last"])
            break
        falls += falls_until(ep, idx, len(ep) - 1)
    dec["falls"] = falls
    return dec


def main():
    calib_root, logs_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    W, S = D.fit_applied(I.calibration(calib_root))
    H = D.hypotheses()
    report = {}
    for d in sorted(x for x in logs_dir.iterdir() if x.is_dir()):
        recs = []
        for s in ("s03", "s06"):
            f = d / s / "observations.npz"
            if f.exists():
                with np.load(f) as z:
                    ep = z["episode"]
                recs.append((s, I.load(d / s), ep))
        if not recs:
            continue
        row = sequential(W, S, H, recs)
        row["truth"] = (d / "truth.txt").read_text().strip() if (d / "truth.txt").exists() else None
        row["speeds"] = [s for s, _, _ in recs]
        report[d.name] = row
        print(f"{d.name:22s} {row['decision']:9s} ratio {row['ratio']:.3f} ticks {row['ticks']} ({row['speed']}) "
              f"falls {row['falls']}{' UNDECIDED' if row['undecided'] else ''}", flush=True)
    out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
