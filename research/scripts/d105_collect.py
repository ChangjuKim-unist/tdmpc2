"""Design 105: d67_collect (DAgger labels with nuisance DR from D67_NDR) with the hypothesis mixture of d105_mix in the labelling
simulator and the identification speeds D105_SPEEDS (default "0.9,1.2") in place of d41_collect's 0.3/0.6. The mixture seed is
D105_SEED + 1000 * round, so every round draws new faults."""
import os
import sys

import d67_ndr

if __name__ == "__main__":
    batch, ndr = d67_ndr.preload()
    assert ndr, "D67_NDR must be set"
    os.environ["D105_SEED"] = str(int(os.environ.get("D105_SEED", "105")) + 1000 * int(sys.argv[2]))
    import d105_mix
    d105_mix.install()
    speeds = os.environ.get("D105_SPEEDS", "0.9,1.2")
    import hydra
    compose = hydra.compose

    def with_speeds(*args, **kwargs):
        overrides = list(kwargs.get("overrides") or [])
        assert "batch.speeds=[0.3,0.6]" in overrides, overrides
        kwargs["overrides"] = [f"batch.speeds=[{speeds}]" if o == "batch.speeds=[0.3,0.6]" else o for o in overrides]
        print(f"D105 labelling speeds [{speeds}]", flush=True)
        return compose(*args, **kwargs)

    hydra.compose = with_speeds
    import d41_collect
    d41_collect.main()
    print(f"D105 collect draws: {d105_mix.summary()}", flush=True)
