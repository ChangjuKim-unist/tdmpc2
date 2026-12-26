"""Design 66 option: sim-to-real nuisances on top of any simulate_batch run (collection or evaluation). D66_NUISANCE is a
comma list of key=value with keys friction (ground friction, nominal 0.8), add_mass (kg on the trunk, nominal 0) and
delay (executed joint targets lag the commands by this many 20 ms control steps; the controller does not know it).
Unset = no change. install(batch) patches simulate_batch.BatchSim.__init__ to edit cfg["sim"] before the env is built.
Design 134: a non-integer delay d (e.g. delay=0.5) is a fractional delay by linear interpolation: with k = floor(d), f = d - k the
executed target is (1 - f) a_{t-k} + f a_{t-k-1} (actions before a reset count as zero), stored as act_delay_steps = k and
act_delay_frac = f; patch_conditions() teaches simdist.rl.conditions.Conditions the fraction (install() calls it; evaluators that
update cfg["sim"] directly call it themselves). Integer delays are unchanged (act_delay_steps only)."""
import math
import os

KEYS = {"friction": ("friction", float), "add_mass": ("add_mass", float), "delay": ("act_delay_steps", int)}


def parse(spec):
    out = {}
    for item in filter(None, (spec or "").split(",")):
        k, v = item.split("=")
        name, cast = KEYS[k.strip()]
        if k.strip() == "delay" and not float(v).is_integer():  # design 134: fractional delay
            d = float(v)
            out["act_delay_steps"], out["act_delay_frac"] = int(math.floor(d)), round(d - math.floor(d), 6)
            continue
        out[name] = cast(v)
    return out


def patch_conditions():
    """Design 134: Conditions with sim.act_delay_frac = f mixes the (integer-)delayed action with the one before it."""
    import torch
    from simdist.rl import conditions as C
    if getattr(C.Conditions, "_d134_frac", False):
        return
    init0, before0, after0 = C.Conditions.__init__, C.Conditions.before_step, C.Conditions.after_step

    def init(self, env, sim_cfg):
        init0(self, env, sim_cfg)
        self.frac = float(sim_cfg.get("act_delay_frac") or 0.0)
        self.prev = torch.zeros((env.num_envs, 12), device=env.device) if self.frac else None
        if self.frac:
            print(f"condition: fractional delay {self.delay + self.frac} control steps "
                  f"(executed = {1 - self.frac:g} x delayed + {self.frac:g} x the action before it)", flush=True)

    def before(self, action):
        out = before0(self, action)
        if not self.frac:
            return out
        mixed = (1.0 - self.frac) * out + self.frac * self.prev
        self.prev = out.clone()
        return mixed

    def after(self, reset):
        after0(self, reset)
        if self.frac:
            mask = torch.as_tensor(reset, device=self.env.device, dtype=torch.bool)
            self.prev[mask] = 0.0

    C.Conditions.__init__, C.Conditions.before_step, C.Conditions.after_step = init, before, after
    C.Conditions._d134_frac = True


def install(batch):
    changes = parse(os.environ.get("D66_NUISANCE"))
    if not changes:
        return None
    if changes.get("act_delay_frac"):
        patch_conditions()
    original = batch.BatchSim.__init__

    def init(self, cfg, *args, **kwargs):
        cfg["sim"].update(changes)
        print(f"D66 nuisance: {changes}", flush=True)
        return original(self, cfg, *args, **kwargs)

    batch.BatchSim.__init__ = init
    return changes
