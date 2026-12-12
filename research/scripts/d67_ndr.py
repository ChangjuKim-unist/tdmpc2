"""Design 67 option: nuisance domain randomization (NDR) for retraining and for the kappa records. D67_NDR is a comma
list: fric=lo:hi (foot/body friction, static = dynamic, all robot shapes, as sim.friction does), mass=lo:hi (kg added to
the trunk, inertia scaled with the mass as Isaac Lab's randomize_rigid_body_mass does), delay=p (each robot executes the
previous command with probability p, else the current one; the controller and the logs keep the commanded action).
Unset = no change (default behaviour of every caller).

- cfg_ranges(cfg): PPO / data-recorder environment configs (after d37_expert.flat), friction and mass draws at startup
  per environment (the training env has 128 robots).
- DelayWrapper(env): gym wrapper for PPO training, delay flag redrawn per robot at every reset.
- install_batch(batch): simulate_batch.BatchSim draws friction, mass and the delay flag per robot at start and at every reset.
- preload(): imports simulate_batch (starts the Isaac app headless) while keeping the caller's argv, then install_batch."""
import os
import sys
from pathlib import Path

import numpy as np

DEFAULT = "fric=0.4:1.0,mass=-1.0:3.0,delay=0.5"


def parse(spec=None):
    spec = os.environ.get("D67_NDR", "") if spec is None else spec
    out = {}
    for item in filter(None, spec.split(",")):
        k, v = item.split("=")
        if k in ("fric", "mass"):
            lo, hi = (float(x) for x in v.split(":"))
            assert lo <= hi, (k, lo, hi)
            out[k] = (lo, hi)
        elif k == "delay":
            out[k] = float(v)
            assert 0.0 <= out[k] <= 1.0
        else:
            raise KeyError(k)
    return out


def cfg_ranges(cfg, ndr=None):
    ndr = parse() if ndr is None else ndr
    if "fric" in ndr:
        mat = cfg.events.physics_material.params
        mat["static_friction_range"] = mat["dynamic_friction_range"] = ndr["fric"]
    if "mass" in ndr:
        cfg.events.add_base_mass.params["mass_distribution_params"] = ndr["mass"]
    print(f"D67 NDR config: {ndr}", flush=True)
    return cfg


try:
    import gymnasium as _gym

    class DelayWrapper(_gym.Wrapper):
        """Per-robot one-step command delay with probability p, redrawn at each robot's reset (PPO training)."""

        def __init__(self, env, p, seed=67):
            super().__init__(env)
            import torch
            self.p = float(p)
            n = env.unwrapped.num_envs
            self.gen = torch.Generator(device="cpu").manual_seed(seed)
            self.dev = env.unwrapped.device
            self.flag = self._draw(n)
            self.prev = None
            print(f"D67 NDR delay wrapper p={self.p}, first draw {int(self.flag.sum())}/{n} delayed", flush=True)

        def _draw(self, n):
            import torch
            return (torch.rand(n, generator=self.gen) < self.p).to(self.dev)

        def step(self, action):
            import torch
            if self.prev is None:
                self.prev = torch.zeros_like(action)
            executed = torch.where(self.flag[:, None], self.prev, action)
            self.prev = action.clone()
            out = self.env.step(executed)
            done = (out[2] | out[3]).to(self.dev).bool()
            if done.any():
                self.prev[done] = 0.0
                self.flag[done] = self._draw(int(done.sum()))
            return out
except ImportError:  # closed-loop simulators do not need it
    pass


class BatchNDR:
    """Per-robot friction, trunk mass and delay flag for simulate_batch, drawn at start and at every reset."""

    def __init__(self, sim, ndr, seed):
        import torch
        self.sim, self.ndr = sim, ndr
        self.robot = sim.env.scene["robot"]
        self.rng = np.random.default_rng(seed)
        self.n = sim.N
        assert int(getattr(sim.cond, "delay", 0)) == 0, "D67 NDR does not stack on a fixed delay"
        from simdist.rl.go1 import BASE_BODY
        ids, names = self.robot.find_bodies(BASE_BODY)
        assert len(ids) == 1, (ids, names)
        self.base = ids[0]
        self.flag = np.zeros(self.n, bool)
        self.prev = None
        self.draws = []
        self.apply(np.arange(self.n))
        self.check()
        original_reset = sim.env._reset_idx

        def reset_with_ndr(env_ids):
            out = original_reset(env_ids)
            self.apply(np.asarray(env_ids.cpu() if hasattr(env_ids, "cpu") else env_ids))
            return out
        sim.env._reset_idx = reset_with_ndr
        cond = sim.cond
        self._before, self._after = cond.before_step, cond.after_step
        cond.before_step, cond.after_step = self.before_step, self.after_step
        self.torch = torch

    def apply(self, ids):
        import torch
        ids = np.asarray(ids, dtype=np.int64)
        if not len(ids):
            return
        t_ids = torch.as_tensor(ids, dtype=torch.long)
        k = len(ids)
        f = self.rng.uniform(*self.ndr["fric"], size=k) if "fric" in self.ndr else None
        m = self.rng.uniform(*self.ndr["mass"], size=k) if "mass" in self.ndr else None
        d = self.rng.random(k) < self.ndr.get("delay", 0.0)
        view = self.robot.root_physx_view
        if f is not None:
            mats = view.get_material_properties()
            ft = torch.as_tensor(f, dtype=mats.dtype)[:, None]
            mats[t_ids, :, 0] = ft
            mats[t_ids, :, 1] = ft
            view.set_material_properties(mats, t_ids)
        if m is not None:
            masses = view.get_masses()
            default = self.robot.data.default_mass
            masses[t_ids, self.base] = default[t_ids, self.base] + torch.as_tensor(m, dtype=masses.dtype)
            view.set_masses(masses, t_ids)
            ratio = masses[t_ids, self.base] / default[t_ids, self.base]
            inertias = view.get_inertias()
            inertias[t_ids, self.base] = self.robot.data.default_inertia[t_ids, self.base] * ratio[:, None]
            view.set_inertias(inertias, t_ids)
        self.flag[ids] = d
        if self.prev is not None:
            self.prev[t_ids.to(self.prev.device)] = 0.0
        if self.draws:
            print(f"D67 NDR reset draw: robots {ids.tolist()} friction {np.round(f, 3).tolist() if f is not None else None} "
                  f"mass {np.round(m, 3).tolist() if m is not None else None} delayed {d.astype(int).tolist()}", flush=True)
        self.draws.append(dict(n=k, fric=None if f is None else [float(f.min()), float(f.max())],
                               mass=None if m is None else [float(m.min()), float(m.max())], delayed=int(d.sum())))

    def check(self):
        """Read the drawn values back from PhysX and print them (first draw)."""
        view = self.robot.root_physx_view
        fric = view.get_material_properties()[:, :, 0]
        extra = view.get_masses()[:, self.base] - self.robot.data.default_mass[:, self.base]
        print(f"D67 NDR readback: friction per robot {[round(float(x), 3) for x in fric.mean(1)]} "
              f"(spread within robot {float((fric.max(1).values - fric.min(1).values).max()):.4f}), "
              f"added trunk mass {[round(float(x), 3) for x in extra]}, delayed {self.flag.astype(int).tolist()}", flush=True)
        if "fric" in self.ndr:
            assert np.all((fric.numpy() >= self.ndr["fric"][0] - 1e-4) & (fric.numpy() <= self.ndr["fric"][1] + 1e-4))
        if "mass" in self.ndr:
            assert np.all((extra.numpy() >= self.ndr["mass"][0] - 1e-3) & (extra.numpy() <= self.ndr["mass"][1] + 1e-3))

    def before_step(self, action):
        action = self._before(action)
        if self.prev is None:
            self.prev = self.torch.zeros_like(action)
        flag = self.torch.as_tensor(self.flag, device=action.device)[:, None]
        executed = self.torch.where(flag, self.prev, action)
        self.prev = action.clone()
        return executed

    def after_step(self, reset):
        self._after(reset)
        mask = self.torch.as_tensor(np.asarray(reset.cpu() if hasattr(reset, "cpu") else reset), dtype=self.torch.bool)
        if self.prev is not None and mask.any():
            self.prev[mask.to(self.prev.device)] = 0.0

    def summary(self):
        n = sum(d["n"] for d in self.draws)
        return dict(ndr=self.ndr, draws=n, delayed=sum(d["delayed"] for d in self.draws), resets=len(self.draws))


def install_batch(batch, ndr=None):
    ndr = parse() if ndr is None else ndr
    if not ndr:
        return None
    original = batch.BatchSim.__init__

    def init(self, cfg, *args, **kwargs):
        original(self, cfg, *args, **kwargs)
        self.ndr = BatchNDR(self, ndr, seed=67000 + int(cfg["sim"]["seed"]))
        print(f"D67 NDR installed: {ndr} (seed {67000 + int(cfg['sim']['seed'])})", flush=True)

    batch.BatchSim.__init__ = init
    return ndr


def preload():
    """Import simulate_batch headless (as the callers do) without losing their argv, then install the NDR."""
    from simdist.utils import paths
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    argv = sys.argv
    sys.argv = [argv[0], "--headless"]
    import simulate_batch as batch
    sys.argv = argv
    return batch, install_batch(batch)
