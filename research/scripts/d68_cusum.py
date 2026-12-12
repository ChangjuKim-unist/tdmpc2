"""Design 68 guard: two-hypothesis CUSUM recovery detection, replacing the 250-tick window sum with threshold kappa.

Per-tick score delta (unchanged, design 42/43/54): loss(equivalent action under the identified fault) - loss(commanded
action); low while the fault is present, high once the actuator is repaired.
Calibration (all in simulation, before deployment): stream the student's own nuisance-DR walking records under the
identified fault (/own, design 67) and under no fault (/own_free, design 68), one score per walking tick.
  mu_fault, mu_free = mean score over all ticks of each record set
  drift = (mu_fault + mu_free) / 2
  h = largest CUSUM value S_t = max(0, S_{t-1} + delta_t - drift) reached in any fault record (S starts at 0 per record)
If mu_free <= mu_fault the two hypotheses are not separated and recovery detection is off (h = inf).
Live: after the start decision picks the student, S accumulates over the student's walking ticks (kept across resets, as the
design-51 window buffer was); the robot switches to the fallback once, irreversibly, when S > h.
Import this module before d52_eval / d65_eval; it patches d51_switch.RepairSwitch (cap) and d54_switch.LegRepairSwitch (leg)."""
from pathlib import Path

import numpy as np

import d51_switch
import d54_switch

FREE = Path("/own_free")


def cusum_path(x, drift):
    s, top = 0.0, 0.0
    for v in x:
        s = max(0.0, s + float(v) - drift)
        top = max(top, s)
    return top


def blocks(xs, width=250):
    """Means of consecutive 250-tick blocks of each record (diagnostic: overlap of the two hypotheses at block level)."""
    out = [x[:len(x) // width * width].reshape(-1, width).mean(axis=1) for x in xs]
    return np.concatenate(out) if out else np.zeros(0)


def first_crossing(x, drift, h):
    s = 0.0
    for t, v in enumerate(x):
        s = max(0.0, s + float(v) - drift)
        if s > h:
            return t
    return -1


def calibrate(guard, directories, scores):
    fault_dirs = [Path(d) for d in directories]
    free_dirs = [FREE / d.name for d in fault_dirs]
    if not all((d / "observations.npz").exists() for d in free_dirs):
        # leg records are named SPEED_SEED and the fault-free records use other seeds (7600+log vs 7500+log): use the
        # same number of fault-free records per speed, in seed order
        free_dirs = []
        for prefix in sorted({d.name.split("_")[0] for d in fault_dirs}):
            n = sum(d.name.split("_")[0] == prefix for d in fault_dirs)
            found = sorted(FREE.glob(f"{prefix}_*"))
            assert len(found) == n, (prefix, found)
            free_dirs += found
    missing = [str(d) for d in free_dirs if not (d / "observations.npz").exists()]
    assert not missing, missing
    fault = [np.asarray(scores(guard, d), np.float64) for d in fault_dirs]
    free = [np.asarray(scores(guard, d), np.float64) for d in free_dirs]
    mu_fault, mu_free = float(np.concatenate(fault).mean()), float(np.concatenate(free).mean())
    out = dict(rule="two-hypothesis CUSUM", mu_fault=mu_fault, mu_free=mu_free, sums=int(sum(len(x) for x in fault)),
               sd_fault=float(np.concatenate(fault).std()), sd_free=float(np.concatenate(free).std()),
               ticks_fault=[len(x) for x in fault], ticks_free=[len(x) for x in free],
               records=[d.name for d in fault_dirs])
    if mu_free <= mu_fault:
        guard.drift, guard.h = 0.0, float("inf")
        out.update(drift=None, h=None, kappa=float("inf"), separated=False)
    else:
        drift = 0.5 * (mu_fault + mu_free)
        tops = [cusum_path(x, drift) for x in fault]
        guard.drift, guard.h = drift, float(max(tops))
        out.update(drift=drift, h=guard.h, kappa=guard.h, separated=True, fault_tops=tops,
                   free_first_crossing=[first_crossing(x, drift, guard.h) for x in free],
                   predicted_delay=guard.h / (mu_free - drift),
                   fault_blocks_above_drift=float((blocks(fault) > drift).mean()),
                   free_blocks_below_drift=float((blocks(free) < drift).mean()))
    guard.kappa = guard.h
    print(f"D68 CUSUM calibration: {out}", flush=True)
    return out


def cap_scores(guard, directory):
    return d51_switch.stream(guard, [directory], 1)


def leg_scores(guard, directory):
    return d54_switch.stream(guard, [directory], 1)[0]


def _decide(original):
    def decide(self):
        out = original(self)
        self.S = np.zeros(len(self.fixed), np.float64)
        return out
    return decide


def cap_choose(self, ctrl, active):
    if self.fixed is None:
        assert not np.any(active)
        return np.zeros(len(active), bool)
    current = (ctrl.proprio_hist[:, -1], ctrl.extero, ctrl.fut_cmds[:, 0], ctrl.acts_hist[:, -1])
    if self.history is None:
        self.history = [np.zeros((len(active), 29, x.shape[-1]), np.float32) for x in current]
    for buf, x in zip(self.history, current):
        buf[:, :-1] = buf[:, 1:]
        buf[:, -1] = x
    self.count = np.where(active, self.count + 1, 0)
    valid = (self.count >= 29) & self.fixed & ~self.tripped
    if valid.any():
        p, e, c, previous = self.history
        a = previous[:, 1:]
        q, v = p[:, :-1, self.q], p[:, :-1, self.v]
        tau = 25. * (.25 * a - q) - .5 * v
        equiv = (q + (np.clip(tau, -23.7 * self.alpha, 23.7 * self.alpha) + .5 * v) / 25.) / .25
        delta = np.asarray(self.loss(p, e, c, equiv)) - np.asarray(self.loss(p, e, c, a))
        if not np.isfinite(delta[valid]).all():
            raise ValueError("nonfinite switch score")
        _update(self, delta, valid)
    return _finish(self, active)


def leg_choose(self, ctrl, active):
    if self.fixed is None:
        assert not np.any(active)
        return np.zeros(len(active), bool)
    delta, valid = self.scores(ctrl, active, mask=self.fixed & ~self.tripped)
    if valid.any():
        _update(self, delta, valid)
    return _finish(self, active)


def _update(self, delta, valid):
    self.S[valid] = np.maximum(0.0, self.S[valid] + delta[valid] - self.drift)
    self.live_n += valid
    trip = valid & (self.S > self.h)
    self.trip_tick[trip] = self.tick
    self.tripped |= trip


def _finish(self, active):
    self.tick += 1
    use = self.fixed & ~self.tripped
    self.active += active
    self.eligible += active
    self.selected += use & active
    self.changes += active & (use != self.previous)
    self.previous = use
    return use


def install():
    R, L = d51_switch.RepairSwitch, d54_switch.LegRepairSwitch
    if getattr(R, "d68", False):
        return
    R.calibrate_repair = lambda self, directories: calibrate(self, directories, cap_scores)
    L.calibrate_repair = lambda self, directories: calibrate(self, directories, leg_scores)
    R.decide, L.decide = _decide(R.decide), _decide(L.decide)
    R.choose, L.choose = cap_choose, leg_choose
    R.d68 = L.d68 = True
    print("D68 two-hypothesis CUSUM guard installed", flush=True)


install()
