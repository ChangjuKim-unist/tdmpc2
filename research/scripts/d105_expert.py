"""Design 105: the design-67 expert pipeline (torque cap U(D45_RANGE) per reset, nuisance DR from D67_NDR, PPO D53_ITERS iterations
from model_4999, export, record, BC) with the hypothesis mixture of d105_mix in every environment (PPO and recording), and with
D62_HOLD=1 design 62's 25-step zero-action hold after resets in PPO (the identification logs hold zero action for 25 steps after
every reset)."""
import argparse
import os
import sys
from pathlib import Path

from simdist.utils import paths

import d37_expert
import d45_expert
import d67_expert
import d105_mix


def train():
    from simdist.rl import conditions
    original = conditions.ConditionEnvWrapper

    def wrapper(env, condition):
        d105_mix.attach(env.unwrapped)
        if os.environ.get("D62_HOLD", "0") == "1":
            import d62_hold
            d62_hold.install()
        return original(env, condition)

    conditions.ConditionEnvWrapper = wrapper
    # d45_expert's first-reset range check would see the leg rows' nominal cap; check cap rows and leg rows separately instead.
    d45_expert.check_range = lambda env: d105_mix.check(env, *d45_expert.RANGE)
    d67_expert.train()


def record(run, iteration):
    _check = d45_expert.check_range

    def check(env):
        _check(env)
        d105_mix.attach(env.unwrapped)

    d45_expert.check_range = check
    d67_expert.record(run, iteration)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "export", "record"])
    p.add_argument("--run")
    p.add_argument("--iteration", type=int)
    args = p.parse_args()
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    if args.stage == "train":
        train()
    elif args.stage == "export":
        d37_expert.export(args.run)
    else:
        record(args.run, args.iteration)
