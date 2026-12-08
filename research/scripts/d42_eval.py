"""Install the log-specific Go1 planner and reuse the paired 20-second evaluation."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import d37_eval


def configure_controller(arm, log_id):
    def configure(batch, cfg):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from simdist.utils import paths
        hashes = {}
        audit = {}
        base_loader = batch.model_utils.load_model_from_ckpt

        def load(directory, step=None):
            name = Path(directory).name
            if name not in ("d42_ft", "d42_mixed"):
                return base_loader(directory, step)
            kind = name.split("_")[-1]
            src = Path("/study/train") / str(log_id) / kind
            data = (src/"dynamics.pkl").read_bytes()
            meta = json.loads((src/"training.json").read_text())
            sha = hashlib.sha256(data).hexdigest()
            assert sha == meta["saved_sha256"] and meta["log_id"] == log_id and meta["arm"] == kind
            hashes[kind] = sha
            model, model_cfg, step = base_loader(str(Path(paths.get_model_checkpoints_dir())/"go1_paper"),368920)
            dyn = nnx.state(model.dynamics, nnx.Param)
            dyn.replace_by_pure_dict(pickle.loads(data))
            nnx.update(model.dynamics, dyn)
            return model, model_cfg, step

        batch.model_utils.load_model_from_ckpt = load
        if arm == "ft":
            cfg["model"]["checkpoint"] = "d42_ft"
        if arm in ("fallback", "switch"):
            cfg["control"]["robust"].update(enabled=True, models=["d42_mixed"], mode="centered_min", hold=1000000, decay=1)
            native = batch.BatchedMppiController
            class Consensus(native):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.robust_gamma.fill(1.)
                    self.gate = None
                    if arm == "switch":
                        from d42_switch import LossSwitch
                        retrained, model_cfg, _ = base_loader(str(Path(paths.get_model_checkpoints_dir())/"d37_final"),369920)
                        self.alternate = native(retrained, model_cfg, self.ctrl_cfg, self.N, self.seeds)
                        self.gate = LossSwitch(self.model, model_cfg, self.N, .3)
                        self.walking = np.zeros(self.N,bool)
                def run_control(self):
                    np.testing.assert_array_equal(self.robust_gamma, np.ones(self.N))
                    first = not audit
                    self.record_next = first
                    use = self.gate.choose(self,self.walking) if self.gate is not None else np.zeros(self.N,bool)
                    start_state = self.state
                    if not use.all():
                        result = super().run_control()
                    if use.any():
                        alt = self.alternate
                        alt.proprio_hist,alt.extero,alt.acts_hist,alt.fut_cmds = self.proprio_hist,self.extero,self.acts_hist,self.fut_cmds
                        alt.state = start_state
                        alt_actions = alt.run_control()
                        if use.all():
                            self.state,result = alt.state,alt_actions
                        else:
                            def select(a,b):
                                return jnp.where(jnp.asarray(use).reshape((-1,)+(1,)*(a.ndim-1)),a,b)
                            self.state = jax.tree.map(select,alt.state,self.state)
                            result = np.where(use[:,None,None],alt_actions,result)
                    if first:
                        # Recompute the first iteration for robot zero, including every candidate
                        # in its centering denominator; score in small batches on the same inputs.
                        acts = np.asarray(self.last_mppi_diag["acts"][0,0])
                        recorded = np.asarray(self.last_mppi_diag["returns"][0,0])
                        x0 = self._model_inputs()
                        def scores(model):
                            @jax.jit
                            def score(xx):
                                out = model.inference(xx)
                                return (out["rewards"]*self.discounts).sum(-1) + out["values"][:,-1]*self.final_discount
                            vals = []
                            for i in range(0,len(acts),32):
                                chunk = acts[i:i+32]
                                x = {k:jnp.repeat(v[:1],32,axis=0) for k,v in x0.items()}
                                x["fut_acts"] = np.pad(chunk,((0,32-len(chunk)),(0,0),(0,0)),mode="edge")
                                vals.extend(np.asarray(score(x))[:len(chunk)])
                            return np.array(vals)
                        a,b = scores(self.model),scores(self.robust_models[0])
                        expected = np.minimum(a-a.mean(), b-b.mean())
                        np.testing.assert_allclose(recorded,expected,atol=2e-3,rtol=2e-3)
                        audit.update(candidates=len(acts), max_abs_score_error=float(abs(recorded-expected).max()))
                    return result
            batch.BatchedMppiController = Consensus
            if arm == "switch":
                original_step = batch.BatchSim.step
                def step(sim):
                    sim.controller.walking = sim.steps_since_reset >= sim.reset_steps
                    return original_step(sim)
                batch.BatchSim.step = step
        def finish(sim):
            switch = None
            if arm == "switch":
                g = sim.controller.gate
                switch = {k:getattr(g,k).tolist() for k in ("active","eligible","selected","changes")}
            return dict(method=arm, log_id=log_id, dynamics=hashes, consensus_audit=audit, switch=switch,
                        controller_horizon=sim.controller.T, physics_seed=cfg["sim"]["seed"])
        return finish
    return configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ft", "fallback", "nominal", "switch", "ungated"])
    parser.add_argument("log_id", type=int, choices=[12,13,14])
    args = parser.parse_args()
    parent = {"nominal": "nominal", "ungated": "estimated"}.get(args.arm, "baseline")
    sys.argv = [sys.argv[0],parent,"planner_eval","--actual-alpha","0.4","--vary-start",
                "--physics-seed",str(6300+args.log_id),"--seed-start",str(6300+args.log_id*10)]
    d37_eval.main(configure_controller(args.arm,args.log_id))


if __name__ == "__main__":
    main()
