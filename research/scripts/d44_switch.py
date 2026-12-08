"""Design 44 guard: the design-43 persistent guard with a threshold calibrated on the identification log D."""
from types import SimpleNamespace

import numpy as np

from d43_switch import PersistentSwitch


class CalibratedSwitch(PersistentSwitch):
    def calibrate(self, directories, percentile=95.0):
        """tau = max(0, q95 of every 50-window sum observed while streaming D through the guard)."""
        sums = []
        for directory in directories:
            probe = PersistentSwitch.__new__(PersistentSwitch)
            probe.__dict__.update({k: v for k, v in self.__dict__.items() if k in ("alpha", "q", "v", "loss")})
            for k in ("count", "active", "eligible", "selected", "changes", "windows"):
                setattr(probe, k, np.zeros(1, int))
            probe.previous = np.zeros(1, bool)
            probe.delta = np.zeros((1, 50), np.float64)
            probe.history = None
            probe.tau = None
            with np.load(directory/"observations.npz") as data:
                p, e, a, c = [data[k] for k in ("proprio", "extero", "actions", "commands")]
                ep, settling = data["episode"], data["settling"]
            for t in range(1, len(ep)):
                before = int(probe.windows[0])
                ctrl = SimpleNamespace(proprio_hist=p[t:t+1, None], extero=e[t:t+1], fut_cmds=c[t:t+1, None],
                                       acts_hist=a[t-1:t, None])
                probe.choose(ctrl, np.array([(not settling[t]) and ep[t] == ep[t-1]]))
                if probe.windows[0] > before and probe.windows[0] >= 50:
                    sums.append(float(probe.delta[0].sum()))
        sums = np.array(sums)
        q = float(np.percentile(sums, percentile))
        self.tau = max(0.0, q)
        return dict(percentile=percentile, q=q, tau=self.tau, sums=len(sums), positive_fraction=float((sums > 0).mean()),
                    sign_rule_fallback_fraction=float((sums >= 0).mean()))
