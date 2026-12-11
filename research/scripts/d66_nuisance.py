"""Design 66 option: sim-to-real nuisances on top of any simulate_batch run (collection or evaluation). D66_NUISANCE is a
comma list of key=value with keys friction (ground friction, nominal 0.8), add_mass (kg on the trunk, nominal 0) and
delay (executed joint targets lag the commands by this many 20 ms control steps; the controller does not know it).
Unset = no change. install(batch) patches simulate_batch.BatchSim.__init__ to edit cfg["sim"] before the env is built."""
import os

KEYS = {"friction": ("friction", float), "add_mass": ("add_mass", float), "delay": ("act_delay_steps", int)}


def parse(spec):
    out = {}
    for item in filter(None, (spec or "").split(",")):
        k, v = item.split("=")
        name, cast = KEYS[k.strip()]
        out[name] = cast(v)
    return out


def install(batch):
    changes = parse(os.environ.get("D66_NUISANCE"))
    if not changes:
        return None
    original = batch.BatchSim.__init__

    def init(self, cfg, *args, **kwargs):
        cfg["sim"].update(changes)
        print(f"D66 nuisance: {changes}", flush=True)
        return original(self, cfg, *args, **kwargs)

    batch.BatchSim.__init__ = init
    return changes
