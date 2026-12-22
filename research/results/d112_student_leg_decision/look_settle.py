"""Unregistered look: body tilt and joint sag during the settling phase (zero actions after each reset), per log cell."""
import sys, glob
import numpy as np
root = sys.argv[1]
cells = {}
for d in sorted(glob.glob(root + "/logs/*")):
    n = d.split("/")[-1]
    kind = n.split("_")[0] + "·" + n.split("_")[1]
    for s in ("s03",):
        try:
            o = np.load(f"{d}/{s}/observations.npz")
        except Exception:
            continue
        st = o["settling"].astype(bool); p = o["proprio"]; ep = o["episode"]
        # first settling segment of the first episode
        first = np.where(st & (ep == ep[0]))[0]
        if len(first) == 0:
            continue
        g = p[first, 6:9]
        tilt = np.degrees(np.arccos(np.clip(-g[:, 2] / np.linalg.norm(g, axis=1), -1, 1)))
        q = p[first, 9:21]
        cells.setdefault(kind, []).append((len(first), tilt[-1], tilt.max(), np.abs(q[-1] - q[0]).max(), int(o["fall_after"][first].any())))
for k, v in sorted(cells.items()):
    a = np.array(v, float)
    print(f"{k:12s} n {len(a):3d} settle ticks {a[:,0].mean():.0f} tilt end mean {a[:,1].mean():5.1f} [min {a[:,1].min():5.1f} max {a[:,1].max():5.1f}] tilt max {a[:,2].mean():5.1f} joint drift max {a[:,3].mean():.3f} setfall {a[:,4].sum():.0f}")
