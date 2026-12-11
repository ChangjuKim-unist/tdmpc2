"""Design 63: the fault is removed mid-trial (tick 500 of 1000, no reset) and stays removed after later resets. Torque cap
(D63_FAULT=cap: design-52 IRG-v7 on logs 24-29, actual cap 0.3 -> 1.0 through simulate_batch's motor switch) and one-leg
fault (D63_FAULT=leg: design-62 IRG-v7c on logs 36-41, FL K_p 0 -> nominal). Arms: IRG with its recovery detection
(irg), the same IRG with recovery detection off (keep: kappa = inf after calibration, so the start controller stays),
and the DR student of the same design (dr, reference). Adds post-removal return, falls, displacement and walking time."""
import os

import numpy as np

import leg_fault

FAULT = os.environ["D63_FAULT"]
REMOVE = 500
assert FAULT in ("cap", "leg")
if FAULT == "cap":
    import d52_eval as base
    import d52_eval as source
else:
    import d62_eval as source  # noqa: E402  (patches d54_eval: plan, configure, ARMS)
    import d54_eval as base
ARMS = ("d63_irg", "d63_keep", "d63_dr")
_plan, _configure = source.plan, source.configure  # kept before base is patched (for the cap, source is base)


def plan(arm, log):
    assert arm in ARMS
    if arm == "d63_dr":
        if FAULT == "cap":
            return False, f"d43_dr_{base.SEED[log]}", None
        return _plan("dr_student", log)
    return _plan("irg7" if FAULT == "cap" else "irg7c", log)


def configure(arm, log, *planned):
    inner0 = _configure(arm, log, *planned)
    keep = arm == "d63_keep"

    def inner(batch, cfg):
        if FAULT == "cap":
            cfg["sim"]["motor_switch_step"] = REMOVE
            cfg["sim"]["motor_switch_strength"] = 1.0
        finish = inner0(batch, cfg)
        previous = batch.BatchSim.step
        post, info = {}, dict(fault=FAULT, remove_tick=REMOVE, keep=keep)

        def remove_leg(sim):
            act = sim.env.scene["robot"].actuators["base_legs"]
            leg_fault.set_leg_kp = lambda *a, **k: None  # later reset draws restore K_p only (d53_legpatch sets the row to KP first)
            act.stiffness[:] = leg_fault.KP
            info["leg_removed_at"] = int(sim.total)

        def step(sim):
            if not post:
                post.update({k: np.zeros(sim.N) for k in ("ret", "falls", "ticks", "dx")})
            if sim.total == REMOVE and FAULT == "leg":
                remove_leg(sim)
            active = sim.steps_since_reset >= sim.reset_steps
            tick = sim.total
            x, rw, nf = sim.root_x(), sim.run_reward.copy(), sim.num_falls.copy()
            out = previous(sim)
            if keep and hasattr(sim.controller, "guard") and getattr(sim.controller.guard, "kappa", None) is not None:
                if np.isfinite(sim.controller.guard.kappa):
                    info["kappa_calibrated"] = float(sim.controller.guard.kappa)
                    sim.controller.guard.kappa = float("inf")
            if tick >= REMOVE:
                moved = active & (sim.steps_since_reset != 0)
                post["ret"][active] += (sim.run_reward - rw)[active]
                post["falls"][active] += (sim.num_falls - nf)[active]
                post["ticks"] += active
                post["dx"][moved] += (sim.root_x() - x)[moved]
            if tick == REMOVE:
                act = sim.env.scene["robot"].actuators["base_legs"]
                info["after_removal"] = dict(effort_limit_min=float(act.effort_limit.min()), stiffness_min=float(act.stiffness.min()))
            return out

        batch.BatchSim.step = step

        def done(sim):
            result = finish(sim)
            act = sim.env.scene["robot"].actuators["base_legs"]
            info["at_end"] = dict(effort_limit_min=float(act.effort_limit.min()), stiffness_min=float(act.stiffness.min()))
            result["post_removal"] = dict(info, return_=post["ret"].tolist(), falls=post["falls"].astype(int).tolist(),
                                          seconds=(post["ticks"] * sim.env.step_dt).tolist(), displacement_m=post["dx"].tolist())
            return result
        return done
    return inner


base.ARMS = ARMS
base.plan = plan
base.configure = configure

if __name__ == "__main__":
    base.main()
