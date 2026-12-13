"""Design 70 guard (cap fault only): recovery detection from a joint-level residual instead of the world-model loss.

Joint model (fitted before deployment, d70_cusum.py fit): per joint and gait-phase bin (4 bins of the leg's clock fraction
frac = (phase / 2 pi + 0.5 + bias) mod 1, trot bias FR/RL 0, FL/RR 0.5), a linear model of the next joint velocity
v[t+1] = w . [tau_t, q_t, v_t, 1] with tau_t = 25 (0.25 a_t - q_t) - 0.5 v_t the PD torque asked of the actuator. Least
squares on the fault-free nuisance-DR records (design 68, own68free) of the OTHER five cap logs (leave-one-log-out), as the
design-70 pilot (d70_pilot.py, window = every phase). Stored in d70_joint_models.json; the evaluation reads D70_LOG.
Per scored walking tick k (the transition k-1 -> k, all known at tick k):
  e_free(d) = (v_k - w . [tau(a_{k-1-d}), q_{k-1}, v_{k-1}, 1])^2 / sigma_j^2, d in {0, 1} (command delay 0 or 1 tick)
  e_fault(d) = same with tau clipped to +-23.7 cap_hat (cap_hat = the identified cap, the guard's alpha)
  joints where the cap binds (|tau(a_{k-1-d})| > 23.7 cap_hat for d = 0 or 1) are informative;
  s_k = sum over informative joints of min_d e_fault - min_d e_free (negative = the clipped hypothesis fits better)
  the tick looks faulty when it has an informative joint and s_k < -CUT (CUT = 5); x_k = -1 then, else 0.
Two-hypothesis CUSUM on informative ticks only (ticks without an informative joint leave S unchanged):
  r_fault, r_free = faulty-looking fraction of informative ticks in the fault records (own67) and fault-free records
  drift = -(r_fault + r_free) / 2; S = max(0, S + x_k - drift); h = largest S in any fault record (full records);
  switch once, irreversibly, when S > h and the student has 250 scored walking ticks (design 69). Off if r_free >= r_fault.
Import after d68_cusum (and d69_cusum); it replaces RepairSwitch.calibrate_repair and RepairSwitch.choose (cap only)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

CUT = 5.0
BINS = 4
MIN_TICKS = 250
BIAS = np.array([0.0, 0.5, 0.5, 0.0])  # FR, FL, RR, RL; joints FR, FL, RR, RL x (hip, thigh, calf)
Q, V, PH = slice(9, 21), slice(21, 33), slice(33, 35)
MODELS = Path(__file__).with_name("d70_joint_models.json")


def bins_of(p):
    """Gait-phase bin per joint (n, 12) from proprio rows (n, 35)."""
    phase = np.arctan2(p[:, PH][:, 1], p[:, PH][:, 0])
    frac = np.remainder(phase[:, None] / (2 * np.pi) + 0.5 + BIAS[None], 1.0)
    return np.repeat(np.clip((frac * BINS).astype(int), 0, BINS - 1), 3, axis=1)


def joint_score(W, S, cap, p0, p1, a0, a1):
    """p0 = proprio at k-1, p1 = proprio at k, a0 = action of tick k-1 (acts_hist[-1] at k), a1 = action of tick k-2.
    Returns (s, informative, faulty) per row."""
    p0, p1, a0, a1 = [np.asarray(x, np.float64) for x in (p0, p1, a0, a1)]
    q, v, y = p0[:, Q], p0[:, V], p1[:, V]
    w = W[np.arange(12)[None], bins_of(p0)]  # (n, 12, 4)
    base = w[..., 1] * q + w[..., 2] * v + w[..., 3]
    lim = 23.7 * cap
    e_free, e_fault, bind = [], [], np.zeros(q.shape, bool)
    for a in (a0, a1):
        tau = 25. * (.25 * a - q) - .5 * v
        e_free.append(((y - (w[..., 0] * tau + base)) / S) ** 2)
        e_fault.append(((y - (w[..., 0] * np.clip(tau, -lim, lim) + base)) / S) ** 2)
        bind |= np.abs(tau) > lim
    s = np.where(bind, np.minimum(*e_fault) - np.minimum(*e_free), 0.0).sum(1)
    informative = bind.any(1)
    return s, informative, informative & (s < -CUT)


def record_scores(W, S, cap, directory):
    """Stream a record exactly as the live guard sees it (d51_switch.stream: acts_hist[-1] at tick t is actions[t-1]).
    Returns (informative, faulty) per scored walking tick."""
    with np.load(Path(directory) / "observations.npz") as d:
        p, a, ep, st = d["proprio"], d["actions"], d["episode"], d["settling"]
    count, idx = 0, []
    for t in range(1, len(ep)):
        count = count + 1 if ((not st[t]) and ep[t] == ep[t - 1]) else 0
        if count >= 29:
            idx.append(t)
    t = np.asarray(idx)
    _, info, faulty = joint_score(W, S, cap, p[t - 1], p[t], a[t - 1], a[t - 2])
    return info, faulty


def cusum(info, faulty, drift):
    s, top, path = 0.0, 0.0, np.zeros(len(info))
    for i, (inf, f) in enumerate(zip(info, faulty)):
        if inf:
            s = max(0.0, s - float(f) - drift)
        top = max(top, s)
        path[i] = s
    return top, path


def load_model():
    log = os.environ["D70_LOG"]
    m = json.loads(MODELS.read_text())[log]
    return np.asarray(m["W"]), np.asarray(m["S"]), m


def calibrate(guard, directories):
    import d68_cusum
    fault_dirs = [Path(d) for d in directories]
    free_dirs = [d68_cusum.FREE / d.name for d in fault_dirs]
    assert all((d / "observations.npz").exists() for d in free_dirs), free_dirs
    guard.jW, guard.jS, meta = load_model()
    cap = float(guard.alpha)
    fault = [record_scores(guard.jW, guard.jS, cap, d) for d in fault_dirs]
    free = [record_scores(guard.jW, guard.jS, cap, d) for d in free_dirs]
    rate = lambda rs: float(sum(f[i].sum() for i, f in rs) / max(sum(i.sum() for i, _ in rs), 1))  # noqa: E731
    r_fault, r_free = rate(fault), rate(free)
    out = dict(rule="joint-residual two-hypothesis CUSUM", cut=CUT, cap=cap, log=meta["log"], fit_logs=meta["fit_logs"],
               r_fault=r_fault, r_free=r_free, info_fault=float(np.mean(np.concatenate([i for i, _ in fault]))),
               info_free=float(np.mean(np.concatenate([i for i, _ in free]))), ticks_fault=[len(i) for i, _ in fault],
               ticks_free=[len(i) for i, _ in free], records=[d.name for d in fault_dirs])
    if r_free >= r_fault:
        guard.drift, guard.h = 0.0, float("inf")
        out.update(drift=None, h=None, kappa=float("inf"), separated=False)
    else:
        drift = -0.5 * (r_fault + r_free)
        tops = [cusum(i, f, drift)[0] for i, f in fault]
        guard.drift, guard.h = drift, float(max(tops))
        first = []
        for i, f in free:
            path = cusum(i, f, drift)[1]
            hit = np.nonzero((path > guard.h) & (np.arange(len(path)) + 1 >= MIN_TICKS))[0]
            first.append(int(hit[0]) if len(hit) else -1)
        out.update(drift=drift, h=guard.h, kappa=guard.h, separated=True, fault_tops=tops, free_first_crossing=first)
    guard.kappa = guard.h
    print(f"D70 joint-residual CUSUM calibration: {out}", flush=True)
    return out


def cap_choose(self, ctrl, active):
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
        _, info, faulty = joint_score(self.jW, self.jS, float(self.alpha), p[:, -2], p[:, -1], a[:, -1], a[:, -2])
        upd = valid & info
        self.S[upd] = np.maximum(0.0, self.S[upd] - faulty[upd].astype(np.float64) - self.drift)
        self.live_n += valid
        trip = valid & (self.live_n >= MIN_TICKS) & (self.S > self.h)
        self.trip_tick[trip] = self.tick
        self.tripped |= trip
    return d68_cusum._finish(self, active)


def fit_models(free_root, out):
    """Leave-one-log-out joint models from own68free/LOG/{s03,s06} (pilot fit, every phase)."""
    sys.path.insert(0, str(Path(__file__).parent))
    import d70_pilot
    d70_pilot.WINDOW = (0.0, 1.0)
    logs = range(24, 30)
    free = {log: [d70_pilot.load(Path(free_root) / str(log) / s) for s in ("s03", "s06")] for log in logs}
    models = {}
    for log in logs:
        fit_logs = [x for x in logs if x != log]
        W, S = d70_pilot.fit([r for x in fit_logs for r in free[x]], 0)
        models[str(log)] = dict(log=log, fit_logs=fit_logs, W=W.tolist(), S=S.tolist(), bins=BINS, window=[0.0, 1.0])
    Path(out).write_text(json.dumps(models) + "\n")


def install():
    import d51_switch
    R = d51_switch.RepairSwitch
    R.calibrate_repair = calibrate
    R.choose = cap_choose
    print("D70 joint-residual CUSUM guard installed (cap)", flush=True)


if __name__ == "__main__":
    fit_models(sys.argv[1], sys.argv[2])
