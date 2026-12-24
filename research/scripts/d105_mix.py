"""Design 105: the hypothesis mixture for the identification walker, applied to an Isaac Lab ManagerBasedRLEnv.

At every reset each environment independently either keeps the torque cap drawn by the cap DR (Go1DR's motor-strength event in
PPO and recording, d41_collect's draw in DAgger labelling) with nominal gains (probability 1 - P_LEG), or becomes a one-leg fault:
one leg drawn uniformly from FR, FL, RR, RL with K_p scale U(K_LEG) on its three joints (K_d fixed) and the nominal cap (23.7 N m).
The cap of a leg-fault environment is put back to nominal in the actuator's compute, so it holds whatever order the reset hooks run
in (d41_collect draws its caps after this patch's draw).

Environment: D105_PLEG (default 0.5), D105_KLEG "lo,hi" (default 0,0.5), D105_SEED (default 105). attach(env) after the env is
built (PPO wrapper, recorder); install() patches ManagerBasedRLEnv.__init__ for the DAgger labelling simulator.
Design 107: D105_LEGS = comma-separated subset of FR,FL,RR,RL that a leg fault may hit (default all four; the draw is unchanged
then), and env._d105_leg_idx holds each row's leg index in leg_fault.LEGS (-1 for cap rows).
Design 121: D105_LEGS may also name "ALL" (leg_fault's every-joint K_p scale, design 64), whose index is len(leg_fault.LEGS) = 4;
the default (D105_LEGS unset) is unchanged."""
import os

import numpy as np

import leg_fault

LOG = []  # one (leg or "cap", K_p scale) per draw
NAMES = leg_fault.LEGS + ("ALL",)  # design 121: "ALL" = every joint (index 4)


def legs():
    """Design 107: the legs a leg fault may hit (D105_LEGS, default all four in leg_fault.LEGS order)."""
    v = os.environ.get("D105_LEGS", "")
    out = tuple(x for x in v.split(",") if x) if v else leg_fault.LEGS
    assert out and all(x in NAMES for x in out) and len(set(out)) == len(out), out
    return out


def params():
    p = float(os.environ.get("D105_PLEG", "0.5"))
    lo, hi = (float(x) for x in os.environ.get("D105_KLEG", "0,0.5").split(","))
    assert 0.0 < p <= 1.0 and 0.0 <= lo <= hi <= 1.0, (p, lo, hi)  # design 106: P_LEG 1 = leg faults only (leg teacher)
    return p, (lo, hi), int(os.environ.get("D105_SEED", "105"))


def summary():
    if not LOG:
        return "no draws"
    kinds = [k for k, _ in LOG]
    legs = {leg: kinds.count(leg) for leg in leg_fault.LEGS + (("ALL",) if "ALL" in kinds else ())}
    ks = [k for kind, k in LOG if kind != "cap"]
    return (f"{len(LOG)} draws, leg share {1 - kinds.count('cap') / len(LOG):.3f} {legs}, "
            f"leg K_p scale {min(ks, default=float('nan')):.3f}-{max(ks, default=float('nan')):.3f}")


def attach(env):
    import torch
    p, (lo, hi), seed = params()
    act = env.scene["robot"].actuators["base_legs"]
    assert torch.allclose(act.stiffness, torch.full_like(act.stiffness, leg_fault.KP)), act.stiffness[0]
    assert float(act.effort_limit.max()) <= leg_fault.LIMIT + 1e-4, float(act.effort_limit.max())
    nominal = torch.full_like(act.effort_limit, leg_fault.LIMIT)
    leg_rows = torch.zeros(env.num_envs, dtype=torch.bool, device=act.effort_limit.device)
    leg_idx = torch.full((env.num_envs,), -1, dtype=torch.long, device=act.effort_limit.device)
    allowed = legs()
    gen = np.random.default_rng(seed)

    def draw(rows):
        rows = np.asarray(rows, dtype=int)
        if len(rows) == 0:
            return
        r = torch.as_tensor(rows, dtype=torch.long, device=act.stiffness.device)
        act.stiffness[r] = leg_fault.KP
        is_leg = gen.random(len(rows)) < p
        which = gen.integers(len(allowed), size=len(rows))
        ks = gen.uniform(lo, hi, size=len(rows))
        leg_rows[r.to(leg_rows.device)] = torch.as_tensor(is_leg, device=leg_rows.device)
        full = np.array([NAMES.index(allowed[w]) for w in which], dtype=np.int64)
        leg_idx[r.to(leg_idx.device)] = torch.as_tensor(np.where(is_leg, full, -1), device=leg_idx.device)
        for j, leg in enumerate(allowed):
            sel = is_leg & (which == j)
            if sel.any():
                leg_fault.set_leg_kp(act, leg, ks[sel], rows[sel])
        before = len(LOG)
        LOG.extend((allowed[w], float(k)) if l else ("cap", 1.0) for l, w, k in zip(is_leg, which, ks))
        if before == 0 or len(LOG) // 100000 > before // 100000:
            print(f"D105 mixture: {summary()}", flush=True)

    draw(np.arange(env.num_envs))
    original_reset = env._reset_idx

    def reset_idx(env_ids, *args, **kwargs):
        out = original_reset(env_ids, *args, **kwargs)
        draw(env_ids.cpu().numpy() if hasattr(env_ids, "cpu") else np.asarray(env_ids))
        return out

    env._reset_idx = reset_idx
    env._d105_leg_rows = leg_rows
    env._d105_leg_idx = leg_idx
    original_compute = act.compute

    def compute(*args, **kwargs):
        if bool(leg_rows.any()):
            act.effort_limit[leg_rows] = nominal[leg_rows]
        return original_compute(*args, **kwargs)

    act.compute = compute
    print(f"D105 mixture attached: P_LEG {p}, leg K_p scale U({lo}, {hi}), seed {seed}, {env.num_envs} envs; {summary()}", flush=True)
    print(f"D105 legs {list(allowed)}", flush=True)


def check(env, lo, hi):
    """Design-45 range check for a mixed environment: cap rows hold caps in [lo, hi] x 23.7 N m with spread and nominal gains;
    leg rows hold a leg K_p scale below 1 and a cap that is nominal (after the actuator compute) or still the drawn one."""
    import torch
    u = env.unwrapped
    act = u.scene["robot"].actuators["base_legs"]
    legs = u._d105_leg_rows
    lim, kp = act.effort_limit, act.stiffness
    cap, leg = lim[~legs], lim[legs]
    if params()[0] < 1.0:
        assert 0 < int(legs.sum()) < u.num_envs, int(legs.sum())
        assert leg_fault.LIMIT * lo - 1e-4 <= float(cap.min()) and float(cap.max()) <= leg_fault.LIMIT * hi + 1e-4, (float(cap.min()), float(cap.max()))
        assert float(cap.max() - cap.min()) > min(1.0, 0.5 * leg_fault.LIMIT * (hi - lo)), (float(cap.min()), float(cap.max()))
        assert torch.allclose(kp[~legs], torch.full_like(kp[~legs], leg_fault.KP))
        span = f"{float(cap.min()):.3f}-{float(cap.max()):.3f} Nm"
    else:  # design 106: leg teacher, every row is a leg fault
        assert bool(legs.all()), int(legs.sum())
        span = "none"
    assert float(kp[legs].min(dim=1).values.max()) < leg_fault.KP and float(leg.max()) <= leg_fault.LIMIT + 1e-4
    nominal = int((leg.min(dim=1).values > leg_fault.LIMIT - 1e-4).sum())
    print(f"D105 check: {int((~legs).sum())} cap rows {span}, {int(legs.sum())} leg rows "
          f"({nominal} at the nominal cap)", flush=True)


def install():
    from isaaclab.envs import ManagerBasedRLEnv
    original = ManagerBasedRLEnv.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        attach(self)

    ManagerBasedRLEnv.__init__ = init
    print("D105 mixture patch installed", flush=True)
