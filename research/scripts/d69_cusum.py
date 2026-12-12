"""Design 69 guard: robust (clipped) two-hypothesis CUSUM. As design 68 (d68_cusum.py), except that every score is clipped
to [m_fault - g, m_free + g] before the CUSUM, where m_fault and m_free are the medians of the per-tick scores in the fault
and fault-free nuisance-DR records and g = m_free - m_fault; the drift is the midpoint of the clipped means and h the
largest clipped CUSUM in the fault records (full records, as design 68). The design-68 pilot showed the fault score is
heavy-tailed (rare blocks near -0.2 pull the mean far below the typical block), which put the mean-midpoint drift below
typical fault walking. Clipping is the least-favourable (Huber) form of the likelihood ratio. The design-51 rule "no switch
before 250 scored walking ticks", dropped in design 68, is restored (design 68 leg false alarms 59-82 ticks after start)."""
import numpy as np

import d68_cusum as base

MIN_TICKS = 250  # as designs 51-67: no switch before 250 scored walking ticks of the student (S accumulates from the start)
from d68_cusum import FREE, first_crossing, cusum_path, blocks  # noqa: F401


def calibrate(guard, directories, scores):
    from pathlib import Path
    fault_dirs = [Path(d) for d in directories]
    free_dirs = [FREE / d.name for d in fault_dirs]
    if not all((d / "observations.npz").exists() for d in free_dirs):
        free_dirs = []
        for prefix in sorted({d.name.split("_")[0] for d in fault_dirs}):
            n = sum(d.name.split("_")[0] == prefix for d in fault_dirs)
            found = sorted(FREE.glob(f"{prefix}_*"))
            assert len(found) == n, (prefix, found)
            free_dirs += found
    fault = [np.asarray(scores(guard, d), np.float64) for d in fault_dirs]
    free = [np.asarray(scores(guard, d), np.float64) for d in free_dirs]
    F, G = np.concatenate(fault), np.concatenate(free)
    m_fault, m_free = float(np.median(F)), float(np.median(G))
    out = dict(rule="clipped two-hypothesis CUSUM", m_fault=m_fault, m_free=m_free, mu_fault=float(F.mean()),
               mu_free=float(G.mean()), sums=int(len(F)), ticks_fault=[len(x) for x in fault], ticks_free=[len(x) for x in free],
               records=[d.name for d in fault_dirs], free_records=[d.name for d in free_dirs])
    if m_free <= m_fault:
        guard.lo, guard.hi, guard.drift, guard.h = -np.inf, np.inf, 0.0, float("inf")
        out.update(drift=None, h=None, kappa=float("inf"), separated=False)
    else:
        g = m_free - m_fault
        guard.lo, guard.hi = m_fault - g, m_free + g
        clip = lambda x: np.clip(x, guard.lo, guard.hi)  # noqa: E731
        drift = 0.5 * (float(clip(F).mean()) + float(clip(G).mean()))
        tops = [cusum_path(clip(x), drift) for x in fault]
        guard.drift, guard.h = drift, float(max(tops))
        out.update(clip=[guard.lo, guard.hi], drift=drift, h=guard.h, kappa=guard.h, separated=True, fault_tops=tops,
                   free_first_crossing=[first_crossing(clip(x), drift, guard.h) for x in free],
                   predicted_delay=guard.h / (float(clip(G).mean()) - drift),
                   fault_blocks_above_drift=float((blocks([clip(x) for x in fault]) > drift).mean()),
                   free_blocks_below_drift=float((blocks([clip(x) for x in free]) < drift).mean()))
    guard.kappa = guard.h
    print(f"D69 clipped CUSUM calibration: {out}", flush=True)
    return out


def _update(self, delta, valid):
    clipped = np.clip(delta, self.lo, self.hi)
    self.S[valid] = np.maximum(0.0, self.S[valid] + clipped[valid] - self.drift)
    self.live_n += valid
    trip = valid & (self.live_n >= MIN_TICKS) & (self.S > self.h)
    self.trip_tick[trip] = self.tick
    self.tripped |= trip


base.calibrate = calibrate  # the guard lambdas installed by d68_cusum look these names up at call time
base._update = _update
print("D69 clipped CUSUM installed", flush=True)
