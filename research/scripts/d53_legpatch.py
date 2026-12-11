"""Design 53: apply the one-leg K_p fault to every Isaac Lab ManagerBasedRLEnv created in this process.

D53_LEG selects the fault (unset = no change):
  "FL:0"           fixed: leg FL at K_p = 25 * 0 (K_d fixed), all environments, re-applied after every reset
  "dr"             per reset: one leg drawn uniformly from FR, FL, RR, RL, its K_p scale from U(0, 1)
  "dr:FL:0,0.05"   per reset: leg FL, K_p scale from U(0, 0.05) (narrow, around an identified value)
  "ALL:0.35"       design 64: fixed uniform gain loss, every joint at K_p = 25 * 0.35
  "dr:ALL:0.3,0.4" design 64: per reset, every joint at one K_p scale drawn from U(0.3, 0.4)
  "drmix"          design 64: the abstract's gain randomization; per reset with probability 1/2 every joint at U(0.2, 1),
                   otherwise one leg drawn from FR, FL, RR, RL at U(0, 1)
D53_SEED seeds the per-reset draws. Call install() after the Isaac app has started and before the env is built."""
import os

import numpy as np

import leg_fault

LOG = []


MIX_ALL = (0.2, 1.0)


def parse(spec):
    if spec == "drmix":
        return "mix", leg_fault.LEGS, (0.0, 1.0)
    if spec.startswith("dr"):
        parts = spec.split(":")
        if len(parts) == 1:
            return "dr", leg_fault.LEGS, (0.0, 1.0)
        lo, hi = (float(x) for x in parts[2].split(","))
        assert parts[1] in leg_fault.LEGS + ("ALL",) and 0.0 <= lo <= hi <= 1.0, spec
        return "dr", (parts[1],), (lo, hi)
    leg, k = spec.split(":")
    assert leg in leg_fault.LEGS + ("ALL",) and 0.0 <= float(k) <= 1.0, spec
    return "fixed", (leg,), (float(k), float(k))


def attach(env, spec, seed):
    import torch
    mode, legs, (lo, hi) = parse(spec)
    act = env.scene["robot"].actuators["base_legs"]
    nominal = float(act.stiffness[0, 0])
    assert abs(nominal - leg_fault.KP) < 1e-6 and torch.allclose(act.stiffness, torch.full_like(act.stiffness, leg_fault.KP)), act.stiffness[0]
    gen = np.random.default_rng(seed)

    def draw(rows):
        rows = np.asarray(rows, dtype=int)
        if len(rows) == 0:
            return
        act.stiffness[torch.as_tensor(rows, device=act.stiffness.device)] = leg_fault.KP
        if mode == "mix":  # design 64: all joints U(0.2, 1) or one leg U(0, 1), each with probability 1/2
            uniform = gen.random(len(rows)) < 0.5
            which = gen.integers(len(legs), size=len(rows))
            ks = np.where(uniform, gen.uniform(*MIX_ALL, size=len(rows)), gen.uniform(lo, hi, size=len(rows)))
            if uniform.any():
                leg_fault.set_leg_kp(act, "ALL", ks[uniform], rows[uniform])
            for j, leg in enumerate(legs):
                sel = ~uniform & (which == j)
                if sel.any():
                    leg_fault.set_leg_kp(act, leg, ks[sel], rows[sel])
            LOG.extend(zip(np.where(uniform, "ALL", np.array(legs)[which]).tolist(), ks.tolist()))
            return
        which = gen.integers(len(legs), size=len(rows)) if len(legs) > 1 else np.zeros(len(rows), int)
        ks = gen.uniform(lo, hi, size=len(rows)) if hi > lo else np.full(len(rows), lo)
        for j, leg in enumerate(legs):
            sel = which == j
            if sel.any():
                leg_fault.set_leg_kp(act, leg, ks[sel], rows[sel])
        LOG.extend(zip([legs[j] for j in which], ks.tolist()))

    draw(np.arange(env.num_envs))
    original = env._reset_idx

    def reset_idx(env_ids, *args, **kwargs):
        out = original(env_ids, *args, **kwargs)
        draw(env_ids.cpu().numpy() if hasattr(env_ids, "cpu") else np.asarray(env_ids))
        return out

    env._reset_idx = reset_idx
    k_seen = act.stiffness.min(dim=1).values / leg_fault.KP
    print(f"D53 leg fault {spec}: {env.num_envs} envs, min K_p scale per env in [{float(k_seen.min()):.3f}, {float(k_seen.max()):.3f}], "
          f"K_d {float(act.damping.min()):.3f}-{float(act.damping.max()):.3f}", flush=True)


def install():
    spec = os.environ.get("D53_LEG")
    if not spec:
        return None
    parse(spec)
    seed = int(os.environ.get("D53_SEED", "0"))
    from isaaclab.envs import ManagerBasedRLEnv
    original = ManagerBasedRLEnv.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        attach(self, spec, seed)

    ManagerBasedRLEnv.__init__ = init
    print(f"D53 leg-fault patch installed: {spec} (seed {seed})", flush=True)
    return spec
