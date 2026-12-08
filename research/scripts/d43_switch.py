"""Design 43 guard: the submitted 50-window loss comparison, initialized from the identification
log and kept across resets. A window enters only when its 29 ticks lie inside one walking bout."""
from types import SimpleNamespace

import numpy as np

from d42_switch import LossSwitch


class PersistentSwitch(LossSwitch):
    def __init__(self, m, cfg, n, alpha):
        super().__init__(m, cfg, n, alpha)
        self.windows = np.zeros(n, int)
        self.tau = None  # design 44 sets a calibrated threshold; None keeps the submitted sign rule

    def choose(self, ctrl, active):
        current = (ctrl.proprio_hist[:,-1], ctrl.extero, ctrl.fut_cmds[:,0], ctrl.acts_hist[:,-1])
        if self.history is None:
            self.history = [np.zeros((len(active),29,x.shape[-1]), np.float32) for x in current]
        for buf,x in zip(self.history,current):
            buf[:,:-1] = buf[:,1:]
            buf[:,-1] = x
        self.count = np.where(active,self.count+1,0)
        self.active += active
        valid = self.count >= 29
        if valid.any():
            p,e,c,previous = self.history
            a = previous[:,1:]
            q,v = p[:,:-1,self.q],p[:,:-1,self.v]
            tau = 25.*(.25*a-q)-.5*v
            equiv = (q + (np.clip(tau,-23.7*self.alpha,23.7*self.alpha)+.5*v)/25.)/.25
            delta = np.asarray(self.loss(p,e,c,equiv)) - np.asarray(self.loss(p,e,c,a))
            if not np.isfinite(delta[valid]).all():
                raise ValueError("nonfinite switch score")
            self.delta[valid,:-1] = self.delta[valid,1:]
            self.delta[valid,-1] = delta[valid]
            self.windows += valid
        eligible = self.windows >= 50
        total = self.delta.sum(axis=1)
        use = eligible & ((total < 0) if self.tau is None else (total <= self.tau))
        self.changes += active & (use != self.previous)
        self.previous = use
        self.eligible += eligible & active
        self.selected += use & active
        return use

    def warm_start(self, rows, directory):
        """Stream one recorded fault log through a fresh one-robot guard and copy its last 50 windows."""
        probe = PersistentSwitch.__new__(PersistentSwitch)
        probe.__dict__.update({k: v for k, v in self.__dict__.items() if k in ("alpha","q","v","loss")})
        for k in ("count","active","eligible","selected","changes","windows"):
            setattr(probe, k, np.zeros(1,int))
        probe.previous = np.zeros(1,bool)
        probe.delta = np.zeros((1,50),np.float64)
        probe.history = None
        probe.tau = None
        with np.load(directory/"observations.npz") as data:
            p,e,a,c = [data[k] for k in ("proprio","extero","actions","commands")]
            ep, settling = data["episode"], data["settling"]
        for t in range(max(1, len(ep) - 2000), len(ep)):  # the log tail; 2,000 ticks hold well over 50 windows
            ctrl = SimpleNamespace(proprio_hist=p[t:t+1,None], extero=e[t:t+1], fut_cmds=c[t:t+1,None],
                                   acts_hist=a[t-1:t,None])
            walking = (not settling[t]) and ep[t] == ep[t-1]
            probe.choose(ctrl, np.array([walking]))
        if probe.windows[0] < 50:
            raise ValueError(f"fewer than 50 complete windows in {directory}")
        self.delta[rows] = probe.delta[0]
        self.windows[rows] = 50
        return dict(source=str(directory), windows=int(probe.windows[0]), initial_sum=float(probe.delta[0].sum()))
