"""Design 107: d106_collect.py with per-leg teachers. The labelling simulator's teacher (policy.rl_run from /work/rl, design 95's cap
teacher) labels the cap rows; each leg-fault row is labelled by the teacher of its leg (D107_LEG_POLICIES = "LEG=path,...", one
TorchScript policy for each of FR, FL, RR, RL), chosen by d105_mix's per-row leg index at every call. Mixture (d105_mix) and
labelling speeds (D105_SPEEDS) as design 105/106; mixture seed D105_SEED + 1000 * round."""
import os
import sys

import d67_ndr

if __name__ == "__main__":
    batch, ndr = d67_ndr.preload()
    assert ndr, "D67_NDR must be set"
    os.environ["D105_SEED"] = str(int(os.environ["D105_SEED"]) + 1000 * int(sys.argv[2]))
    import d105_mix
    import leg_fault
    d105_mix.install()
    speeds = os.environ["D105_SPEEDS"]
    import hydra
    compose = hydra.compose

    def with_speeds(*args, **kwargs):
        overrides = list(kwargs.get("overrides") or [])
        assert "batch.speeds=[0.3,0.6]" in overrides, overrides
        kwargs["overrides"] = [f"batch.speeds=[{speeds}]" if o == "batch.speeds=[0.3,0.6]" else o for o in overrides]
        print(f"D105 labelling speeds [{speeds}]", flush=True)
        return compose(*args, **kwargs)

    hydra.compose = with_speeds
    import torch
    paths = dict(item.split("=", 1) for item in os.environ["D107_LEG_POLICIES"].split(","))
    assert sorted(paths) == sorted(leg_fault.LEGS), paths
    legs = {leg_fault.LEGS.index(k): torch.jit.load(v).eval().to("cuda:0") for k, v in paths.items()}
    counts = dict(calls=0, cap=0, **{k: 0 for k in leg_fault.LEGS})
    original_init = batch.BatchSim.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        cap = self.rl_policy
        assert cap is not None
        env = getattr(self.env, "unwrapped", self.env)
        idx = env._d105_leg_idx

        def dispatch(obs):
            action = cap(obs)
            which = idx.to(action.device)
            counts["calls"] += 1
            counts["cap"] += int((which < 0).sum())
            for j, policy in legs.items():
                sel = which == j
                n = int(sel.sum())
                if n:
                    counts[leg_fault.LEGS[j]] += n
                    action = torch.where(sel[:, None], policy(obs), action)
            return action

        self.rl_policy = dispatch
        print(f"D107 per-leg teachers: cap rows <- {self.cfg['policy']['rl_run']} it {self.cfg['policy']['iteration']}, "
              f"leg rows <- {paths}", flush=True)

    batch.BatchSim.__init__ = init
    app_close = batch.simulation_app.close

    def close(*args, **kwargs):  # d41_collect closes the app in its finally block, which ends the process
        print(f"D105 collect draws: {d105_mix.summary()}", flush=True)
        print(f"D107 teacher calls {counts['calls']}, row labels: {counts}", flush=True)
        return app_close(*args, **kwargs)

    batch.simulation_app.close = close
    import d41_collect
    d41_collect.main()
