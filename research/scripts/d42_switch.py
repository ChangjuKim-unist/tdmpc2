"""Per-environment comparison of the last 50 completed three-step latent losses."""
import jax
import jax.numpy as jnp
import numpy as np


class LossSwitch:
    def __init__(self, m, cfg, n, alpha):
        self.alpha = alpha
        sections = {}
        offset = 0
        for f in cfg["system"]["proprio_obs"]["types"]:
            sections[f["name"]] = slice(offset,offset+f["dim"])
            offset += f["dim"]
        self.q, self.v = sections["joint_pos"], sections["joint_vel"]
        self.count = np.zeros(n,int)
        self.active = np.zeros(n,int)
        self.eligible = np.zeros(n,int)
        self.selected = np.zeros(n,int)
        self.changes = np.zeros(n,int)
        self.previous = np.zeros(n,bool)
        self.delta = np.zeros((n,50),np.float64)
        self.history = None

        @jax.jit
        def loss(p, e, c, a):
            # p/e/c cover [t-28,t]; a covers [t-28,t-1]. Prediction starts at t-3.
            x = dict(proprio_obs_hist=p[:,:26],extero_obs=e[:,25],acts_hist=a[:,:25],
                     fut_acts=jnp.take(a,25+jnp.minimum(jnp.arange(25),2),axis=1),
                     fut_cmds=jnp.take(c,25+jnp.minimum(jnp.arange(26),3),axis=1))
            y = m.scaler.scale(dict(proprio_obs=p[:,-3:],extero_obs=e[:,-3:]))
            z = m.encode_latent(y["proprio_obs"].reshape(-1,p.shape[-1]),
                                y["extero_obs"].reshape(-1,e.shape[-1]),deterministic=True)
            pred = m(x,deterministic=True)["latents"][:,:3]
            return jnp.mean((pred-z.reshape(pred.shape))**2,axis=-1) @ jnp.array([1.,.5,.25])
        self.loss = loss

    def choose(self, ctrl, active):
        current = (ctrl.proprio_hist[:,-1], ctrl.extero, ctrl.fut_cmds[:,0], ctrl.acts_hist[:,-1])
        if self.history is None:
            self.history = [np.zeros((len(active),29,x.shape[-1]), np.float32) for x in current]
        for buf,x in zip(self.history,current):
            buf[:,:-1] = buf[:,1:]
            buf[:,-1] = x
        self.count = np.where(active,self.count+1,0)
        self.active += active
        self.delta[~active] = 0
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
        eligible = self.count >= 78
        use = eligible & (self.delta.sum(axis=1)<0)
        self.changes += active & (use != self.previous)
        self.previous = use
        self.eligible += eligible
        self.selected += use
        return use
