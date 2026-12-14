"""Design 72 guard (leg fault only): recovery detection from the joint-level residual, as the design-70 cap guard, with the
fault hypothesis of the identified one-leg K_p fault instead of the torque cap.

Joint model: d72_joint_model.json = the design-71 joint model (per joint and gait-phase bin, v[t+1] = w . [tau, q, v, 1]),
fitted by least squares on the simulation calibration logs without nuisance (design 55 calib_FL*, design 64 calib_ALL*) with
their true applied torque (d71_pilot.fit_applied via d71_identify.calibration). One model for every leg log; the same model
identifies the fault (d72_identify.py). Neither evaluation trials nor the design-67/68 records enter the fit.
Per scored walking tick k (transition k-1 -> k, all known at tick k), g = the identified per-joint K_p scale (guard.gains):
  e_free(d)  = (v_k - w . [tau(a_{k-1-d}), q_{k-1}, v_{k-1}, 1])^2 / sigma_j^2,  tau = 25 (0.25 a - q) - 0.5 v,  d in {0, 1}
  e_fault(d) = same with tau_g = g 25 (0.25 a - q) - 0.5 v
  s_k = sum over joints with g_j < 1 of min_d e_fault - min_d e_free; the tick looks faulty when s_k < -CUT (CUT = 5).
Every scored tick is informative (the identified leg always carries the hypothesis). CUSUM as design 70:
  r_fault, r_free = faulty-looking fraction of ticks in the fault records (/own, design 67) and the fault-free records
  (/own_free, design 68, same number per speed in seed order as design 68); drift = -(r_fault + r_free) / 2;
  S = max(0, S + x_k - drift), x_k = -1 if faulty-looking else 0; h = largest S in any fault record (full records);
  switch once, irreversibly, when S > h and the student has 250 scored walking ticks. Off if r_free >= r_fault.
Import after d68_cusum; it replaces LegRepairSwitch.calibrate_repair (wrapped by d65_eval) and LegRepairSwitch.choose."""
import json
import sys
from pathlib import Path

import numpy as np

CUT = 5.0
BINS = 4
MIN_TICKS = 250
BIAS = np.array([0.0, 0.5, 0.5, 0.0])  # FR, FL, RR, RL
Q, V, PH = slice(9, 21), slice(21, 33), slice(33, 35)
MODEL = Path(__file__).with_name("d72_joint_model.json")


def bins_of(p):
    phase = np.arctan2(p[:, PH][:, 1], p[:, PH][:, 0])
    frac = np.remainder(phase[:, None] / (2 * np.pi) + 0.5 + BIAS[None], 1.0)
    return np.repeat(np.clip((frac * BINS).astype(int), 0, BINS - 1), 3, axis=1)


def leg_score(W, S, g, p0, p1, a0, a1):
    """p0 = proprio at k-1, p1 = proprio at k, a0 = action of tick k-1, a1 = action of tick k-2. Returns (s, faulty)."""
    p0, p1, a0, a1 = [np.asarray(x, np.float64) for x in (p0, p1, a0, a1)]
    g = np.asarray(g, np.float64)
    q, v, y = p0[:, Q], p0[:, V], p1[:, V]
    w = W[np.arange(12)[None], bins_of(p0)]
    base = w[..., 1] * q + w[..., 2] * v + w[..., 3]
    e_free, e_fault = [], []
    for a in (a0, a1):
        u = 25. * (.25 * a - q)
        e_free.append(((y - (w[..., 0] * (u - .5 * v) + base)) / S) ** 2)
        e_fault.append(((y - (w[..., 0] * (g * u - .5 * v) + base)) / S) ** 2)
    s = np.where((g < 1)[None], np.minimum(*e_fault) - np.minimum(*e_free), 0.0).sum(1)
    return s, s < -CUT


def record_scores(W, S, g, directory):
    """Stream a record as the live guard sees it (acts_hist[-1] at tick t is actions[t-1]); faulty flag per scored tick."""
    with np.load(Path(directory) / "observations.npz") as d:
        p, a, ep, st = d["proprio"], d["actions"], d["episode"], d["settling"]
    count, idx = 0, []
    for t in range(1, len(ep)):
        count = count + 1 if ((not st[t]) and ep[t] == ep[t - 1]) else 0
        if count >= 29:
            idx.append(t)
    t = np.asarray(idx)
    return leg_score(W, S, g, p[t - 1], p[t], a[t - 1], a[t - 2])[1]


def cusum(faulty, drift):
    s, top, path = 0.0, 0.0, np.zeros(len(faulty))
    for i, f in enumerate(faulty):
        s = max(0.0, s - float(f) - drift)
        top = max(top, s)
        path[i] = s
    return top, path


def load_model():
    m = json.loads(MODEL.read_text())
    return np.asarray(m["W"]), np.asarray(m["S"])


def calibrate(guard, directories):
    import d68_cusum
    fault_dirs = [Path(d) for d in directories]
    free_dirs = []
    for prefix in sorted({d.name.split("_")[0] for d in fault_dirs}):
        n = sum(d.name.split("_")[0] == prefix for d in fault_dirs)
        found = sorted(d68_cusum.FREE.glob(f"{prefix}_*"))
        assert len(found) == n, (prefix, found)
        free_dirs += found
    assert all((d / "observations.npz").exists() for d in free_dirs), free_dirs
    guard.jW, guard.jS = load_model()
    g = np.asarray(guard.gains, np.float64)
    fault = [record_scores(guard.jW, guard.jS, g, d) for d in fault_dirs]
    free = [record_scores(guard.jW, guard.jS, g, d) for d in free_dirs]
    r_fault = float(np.concatenate(fault).mean())
    r_free = float(np.concatenate(free).mean())
    out = dict(rule="joint-residual two-hypothesis CUSUM (leg)", cut=CUT, gains=g.tolist(), r_fault=r_fault, r_free=r_free,
               ticks_fault=[len(x) for x in fault], ticks_free=[len(x) for x in free], sums=int(sum(len(x) for x in fault)),
               records=[d.name for d in fault_dirs],
               free_records=[d.name for d in free_dirs])
    if r_free >= r_fault or not (g < 1).any():
        guard.drift, guard.h = 0.0, float("inf")
        out.update(drift=None, h=None, kappa=float("inf"), separated=False)
    else:
        drift = -0.5 * (r_fault + r_free)
        tops = [cusum(f, drift)[0] for f in fault]
        guard.drift, guard.h = drift, float(max(tops))
        first = []
        for f in free:
            path = cusum(f, drift)[1]
            hit = np.nonzero((path > guard.h) & (np.arange(len(path)) + 1 >= MIN_TICKS))[0]
            first.append(int(hit[0]) if len(hit) else -1)
        out.update(drift=drift, h=guard.h, kappa=guard.h, separated=True, fault_tops=tops, free_first_crossing=first)
    guard.kappa = guard.h
    print(f"D72 leg joint-residual CUSUM calibration: {out}", flush=True)
    return out


def leg_choose(self, ctrl, active):
    import d68_cusum
    if self.fixed is None:
        assert not np.any(active)
        return np.zeros(len(active), bool)
    current = (ctrl.proprio_hist[:, -1], ctrl.acts_hist[:, -1])
    if self.history is None:
        self.history = [np.zeros((len(active), 29, x.shape[-1]), np.float32) for x in current]
    for buf, x in zip(self.history, current):
        buf[:, :-1] = buf[:, 1:]
        buf[:, -1] = x
    self.count = np.where(active, self.count + 1, 0)
    valid = (self.count >= 29) & self.fixed & ~self.tripped
    if valid.any():
        p, a = self.history
        _, faulty = leg_score(self.jW, self.jS, self.gains, p[:, -2], p[:, -1], a[:, -1], a[:, -2])
        self.S[valid] = np.maximum(0.0, self.S[valid] - faulty[valid].astype(np.float64) - self.drift)
        self.live_n += valid
        trip = valid & (self.live_n >= MIN_TICKS) & (self.S > self.h)
        self.trip_tick[trip] = self.tick
        self.tripped |= trip
    return d68_cusum._finish(self, active)


def fit_model(calib_root, out):
    """The design-71 joint model (calibration logs, true applied torque) stored for the guard."""
    sys.path.insert(0, str(Path(__file__).parent))
    import d71_identify
    import d71_pilot
    items = d71_identify.calibration(Path(calib_root))
    W, S = d71_pilot.fit_applied(items)
    Path(out).write_text(json.dumps(dict(W=W.tolist(), S=S.tolist(), bins=BINS, calibration_logs=len(items),
                                         source="d71_identify.calibration + d71_pilot.fit_applied")) + "\n")


def install():
    import d54_switch
    L = d54_switch.LegRepairSwitch
    L.calibrate_repair = calibrate
    L.choose = leg_choose
    print("D72 joint-residual CUSUM guard installed (leg)", flush=True)


if __name__ == "__main__":
    fit_model(sys.argv[1], sys.argv[2])
