"""Design 54 guard for the one-leg K_p fault: the design-52 guard (start decision from the identification log, one-way
repair check with kappa from the student's own record) with the score's equivalent action computed for the identified leg
fault (leg_fault.equivalent) instead of the torque cap. The score definition is otherwise unchanged (design 42/43)."""
from types import SimpleNamespace

import numpy as np

import leg_fault
from d42_switch import LossSwitch

WINDOW = 250


class LegScore(LossSwitch):
    """Per-tick score delta = loss(equivalent actions under the identified fault) - loss(logged actions), design-43 windows."""

    def __init__(self, m, cfg, n, gains):
        super().__init__(m, cfg, n, 1.0)
        self.gains = np.asarray(gains, np.float64)
        self.windows = np.zeros(n, int)

    def scores(self, ctrl, active, mask=None):
        """Push one tick into the 29-tick history; return (delta, valid) for windows inside one walking bout."""
        current = (ctrl.proprio_hist[:, -1], ctrl.extero, ctrl.fut_cmds[:, 0], ctrl.acts_hist[:, -1])
        if self.history is None:
            self.history = [np.zeros((len(active), 29, x.shape[-1]), np.float32) for x in current]
        for buf, x in zip(self.history, current):
            buf[:, :-1] = buf[:, 1:]
            buf[:, -1] = x
        self.count = np.where(active, self.count + 1, 0)
        valid = self.count >= 29
        if mask is not None:
            valid &= mask
        delta = None
        if valid.any():
            p, e, c, previous = self.history
            a = previous[:, 1:]
            q, v = p[:, :-1, self.q], p[:, :-1, self.v]
            equiv = leg_fault.equivalent(a, q, v, self.gains).astype(np.float32)
            delta = np.asarray(self.loss(p, e, c, equiv)) - np.asarray(self.loss(p, e, c, a))
            if not np.isfinite(delta[valid]).all():
                raise ValueError("nonfinite switch score")
        return delta, valid


def stream(guard, directories, width, start_tail=None):
    """Rolling width-sums of the score while streaming recorded logs through a fresh one-robot copy of the guard.
    Returns (sums, last width scores of the final log)."""
    sums, last = [], None
    for directory in directories:
        probe = LegScore.__new__(LegScore)
        probe.__dict__.update({k: v for k, v in guard.__dict__.items() if k in ("alpha", "q", "v", "loss", "gains")})
        probe.count = np.zeros(1, int)
        probe.history = None
        buf, n = np.zeros(width), 0
        with np.load(directory / "observations.npz") as data:
            p, e, a, c = [data[k] for k in ("proprio", "extero", "actions", "commands")]
            ep, settling = data["episode"], data["settling"]
        first = 1 if start_tail is None else max(1, len(ep) - start_tail)
        for t in range(first, len(ep)):
            ctrl = SimpleNamespace(proprio_hist=p[t:t+1, None], extero=e[t:t+1], fut_cmds=c[t:t+1, None], acts_hist=a[t-1:t, None])
            delta, valid = probe.scores(ctrl, np.array([(not settling[t]) and ep[t] == ep[t-1]]))
            if valid[0]:
                buf[:-1] = buf[1:]
                buf[-1] = delta[0]
                n += 1
                if n >= width:
                    sums.append(float(buf.sum()))
        last = (buf.copy(), n)
    return np.array(sums), last


class LegRepairSwitch(LegScore):
    fixed = None

    def __init__(self, m, cfg, n, gains):
        super().__init__(m, cfg, n, gains)
        self.tau = None
        self.kappa = None

    def calibrate(self, directories, percentile=95.0):
        sums, _ = stream(self, directories, 50)
        q = float(np.percentile(sums, percentile))
        self.tau = max(0.0, q)
        return dict(percentile=percentile, q=q, tau=self.tau, sums=len(sums), positive_fraction=float((sums > 0).mean()))

    def warm_start(self, rows, directory):
        _, (buf, n) = stream(self, [directory], 50, start_tail=2000)
        if n < 50:
            # Frequent falls can leave fewer than 50 complete windows in the 2000-tick tail; the registered
            # quantity is the log's last 50 windows, so search the whole log (identical result when the tail suffices).
            _, (buf, n) = stream(self, [directory], 50)
        if n < 50:
            raise ValueError(f"fewer than 50 complete windows in {directory}")
        self.delta[rows] = buf
        return dict(source=str(directory), windows=int(n), initial_sum=float(buf.sum()))

    def calibrate_repair(self, directories):
        sums, _ = stream(self, directories, WINDOW)
        self.kappa = float(sums.max())
        return dict(window=WINDOW, kappa=self.kappa, sums=len(sums), median=float(np.median(sums)))

    def decide(self):
        n = len(self.delta)
        self.fixed = self.delta.sum(axis=1) <= self.tau
        self.previous = self.fixed.copy()
        self.live = np.zeros((n, WINDOW), np.float64)
        self.live_n = np.zeros(n, int)
        self.tripped = np.zeros(n, bool)
        self.trip_tick = np.full(n, -1)
        self.tick = 0
        self.history = None
        self.count = np.zeros(n, int)
        return self.fixed.tolist()

    def choose(self, ctrl, active):
        if self.fixed is None:
            assert not np.any(active)
            return np.zeros(len(active), bool)
        delta, valid = self.scores(ctrl, active, mask=self.fixed & ~self.tripped)
        if valid.any():
            self.live[valid, :-1] = self.live[valid, 1:]
            self.live[valid, -1] = delta[valid]
            self.live_n += valid
            trip = valid & (self.live_n >= WINDOW) & (self.live.sum(axis=1) > self.kappa)
            self.trip_tick[trip] = self.tick
            self.tripped |= trip
        self.tick += 1
        use = self.fixed & ~self.tripped
        self.active += active
        self.eligible += active
        self.selected += use & active
        self.changes += active & (use != self.previous)
        self.previous = use
        return use
