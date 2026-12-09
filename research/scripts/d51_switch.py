"""Design 51 guard: the design-47 once-decided guard plus a one-way repair check.
After the start decision picks the student, live per-tick scores are summed over the last L; if the sum exceeds
kappa (the largest L-sum seen while streaming the identification log D), the robot switches to the fallback once
and stays there."""
from types import SimpleNamespace

import numpy as np

from d44_switch import CalibratedSwitch
from d43_switch import PersistentSwitch

WINDOW = 250


def stream(guard, directories, width):
    """All rolling width-sums of the per-tick score while streaming recorded logs through a fresh one-robot guard."""
    sums = []
    for directory in directories:
        probe = PersistentSwitch.__new__(PersistentSwitch)
        probe.__dict__.update({k: v for k, v in guard.__dict__.items() if k in ("alpha", "q", "v", "loss")})
        for k in ("count", "active", "eligible", "selected", "changes", "windows"):
            setattr(probe, k, np.zeros(1, int))
        probe.previous = np.zeros(1, bool)
        probe.delta = np.zeros((1, width), np.float64)
        probe.history = None
        probe.tau = None
        with np.load(directory / "observations.npz") as data:
            p, e, a, c = [data[k] for k in ("proprio", "extero", "actions", "commands")]
            ep, settling = data["episode"], data["settling"]
        for t in range(1, len(ep)):
            before = int(probe.windows[0])
            ctrl = SimpleNamespace(proprio_hist=p[t:t+1, None], extero=e[t:t+1], fut_cmds=c[t:t+1, None], acts_hist=a[t-1:t, None])
            probe.choose(ctrl, np.array([(not settling[t]) and ep[t] == ep[t-1]]))
            if probe.windows[0] > before and probe.windows[0] >= width:
                sums.append(float(probe.delta[0].sum()))
    return np.array(sums)


class RepairSwitch(CalibratedSwitch):
    fixed = None

    def calibrate_repair(self, directories):
        sums = stream(self, directories, WINDOW)
        self.kappa = float(sums.max())
        return dict(window=WINDOW, kappa=self.kappa, sums=len(sums), median=float(np.median(sums)))

    def decide(self):
        """Start decision (design 47): student when the warm-started 50-sum <= tau. Then reset the live buffers."""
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
        if self.fixed is None:  # planner compile call in BatchSim.__init__, before the first step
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
