"""Design 106: d105_collect.py (DAgger labels with nuisance DR, the d105_mix hypothesis mixture and the identification speeds) with
per-hypothesis teachers. The labelling simulator's teacher (policy.rl_run from /work/rl, the cap teacher of design 95) labels the
cap rows; the leg teacher (TorchScript policy D106_LEG_POLICY) labels the rows that the mixture made leg faults (d105_mix's leg-row
mask, read at every call, so it follows every reset). Both teachers see the same privileged observation. The mixture seed is
D105_SEED + 1000 * round, as design 105."""
import os
import sys

import d67_ndr

if __name__ == "__main__":
    batch, ndr = d67_ndr.preload()
    assert ndr, "D67_NDR must be set"
    os.environ["D105_SEED"] = str(int(os.environ["D105_SEED"]) + 1000 * int(sys.argv[2]))
    import d105_mix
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
    leg_path = os.environ["D106_LEG_POLICY"]
    leg = torch.jit.load(leg_path).eval().to("cuda:0")
    counts = dict(calls=0, leg_labels=0, cap_labels=0)
    original_init = batch.BatchSim.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        cap = self.rl_policy
        assert cap is not None
        env = getattr(self.env, "unwrapped", self.env)
        rows = env._d105_leg_rows

        def dispatch(obs):
            a_cap, a_leg = cap(obs), leg(obs)
            mask = rows.to(a_cap.device)
            counts["calls"] += 1
            counts["leg_labels"] += int(mask.sum())
            counts["cap_labels"] += int((~mask).sum())
            return torch.where(mask[:, None], a_leg, a_cap)

        self.rl_policy = dispatch
        print(f"D106 per-hypothesis teachers: cap rows <- {self.cfg['policy']['rl_run']} it {self.cfg['policy']['iteration']}, "
              f"leg rows <- {leg_path}", flush=True)

    batch.BatchSim.__init__ = init
    app_close = batch.simulation_app.close

    def close(*args, **kwargs):  # d41_collect closes the app in its finally block, which ends the process
        print(f"D105 collect draws: {d105_mix.summary()}", flush=True)
        print(f"D106 teacher calls {counts['calls']}, row labels: leg {counts['leg_labels']}, cap {counts['cap_labels']}", flush=True)
        return app_close(*args, **kwargs)

    batch.simulation_app.close = close
    import d41_collect
    d41_collect.main()
