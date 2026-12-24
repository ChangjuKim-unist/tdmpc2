"""Design 67: the design-45 expert pipeline (torque cap U(D45_RANGE) per reset, PPO 240 iterations from model_4999, record,
BC) with nuisance domain randomization from D67_NDR (d67_ndr): friction and trunk mass drawn per robot at startup in PPO
and in the BC recording, and the one-step command delay per robot and reset in PPO (the data recorder has no delay)."""
import argparse
import sys
from pathlib import Path

from simdist.utils import paths

import d37_expert
import d45_expert
import d67_ndr

NDR = d67_ndr.parse()
assert NDR, "D67_NDR must be set"
_flat = d37_expert.flat


def flat(cfg):
    return d67_ndr.cfg_ranges(_flat(cfg), NDR)


d37_expert.flat = flat


def report(env, where):
    robot = env.unwrapped.scene["robot"]
    view = robot.root_physx_view
    mats = view.get_material_properties()
    from simdist.rl.go1 import BASE_BODY
    base = robot.find_bodies(BASE_BODY)[0][0]
    extra = view.get_masses()[:, base] - robot.data.default_mass[:, base]
    print(f"D67 NDR check ({where}): friction {float(mats[..., 0].min()):.3f}-{float(mats[..., 0].max()):.3f}, "
          f"added trunk mass {float(extra.min()):.3f}-{float(extra.max()):.3f} kg over {mats.shape[0]} robots", flush=True)
    if "fric" in NDR:
        lo, hi = NDR["fric"]
        f = mats[..., 0]
        if hi < 1.0 - 1e-4:  # design 124: the Isaac Lab friction event draws the feet only; other shapes keep the default 1.0
            f = f[(f - 1.0).abs() > 1e-4]
            assert f.numel() >= 4 * mats.shape[0], (f.numel(), tuple(mats.shape))
            print(f"D67 NDR check ({where}): drawn shapes {f.numel()} (>= 4 feet x {mats.shape[0]} robots), friction "
                  f"{float(f.min()):.3f}-{float(f.max()):.3f}", flush=True)
        assert lo - 1e-4 <= float(f.min()) and float(f.max()) <= hi + 1e-4
        assert float(f.max()) - float(f.min()) > 0.25 * (hi - lo)
    if "mass" in NDR:
        # the startup event adds U(mass) to the default mass recorded by Isaac Lab (default_mass already includes it in
        # some versions); only check the spread across robots here
        assert float(extra.max()) - float(extra.min()) > 0.25 * (NDR["mass"][1] - NDR["mass"][0]) or \
            float(view.get_masses()[:, base].max() - view.get_masses()[:, base].min()) > 0.25 * (NDR["mass"][1] - NDR["mass"][0])


def train():
    from simdist.rl import conditions
    original = conditions.ConditionEnvWrapper

    def wrapper(env, condition):
        inner = original(env, condition)
        report(env, "PPO")
        return d67_ndr.DelayWrapper(inner, NDR["delay"]) if NDR.get("delay") else inner

    conditions.ConditionEnvWrapper = wrapper
    d45_expert.train()


def record(run, iteration):
    _check = d45_expert.check_range

    def check(env):
        _check(env)
        report(env, "record")
    d45_expert.check_range = check
    d45_expert.record(run, iteration)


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
