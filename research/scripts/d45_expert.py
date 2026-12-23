"""Design 45: the design-37 expert pipeline with the torque cap randomized per reset over U(0.3, 1.0)
(the identification grid), using SimDist's Go1DR event. Same PPO budget as the identified expert."""
import argparse
import json
import os
import sys
from pathlib import Path

from simdist.utils import paths

import d37_expert

# Design 46 sets D45_RANGE="v,v" to train at one fixed cap with the same code; the default is design 45's range.
RANGE = tuple(float(x) for x in os.environ.get("D45_RANGE", "0.3,1.0").split(","))
assert len(RANGE) == 2 and 0.1 <= RANGE[0] <= RANGE[1] <= 1.0, RANGE  # design 49: lower edge down to the extended grid (0.1)


def check_range(env):
    import torch
    motor = env.unwrapped.scene["robot"].actuators["base_legs"]
    lim = motor.effort_limit
    lo, hi = float(lim.min()), float(lim.max())
    # Design 47: a narrow range (width below 0.0844, i.e. under 2 Nm) needs half its width; wider ranges keep the 1 Nm check.
    spread = hi - lo > min(1.0, 0.5 * 23.7 * (RANGE[1] - RANGE[0])) if RANGE[1] > RANGE[0] else hi - lo < 1e-4
    assert 23.7 * RANGE[0] - 1e-4 <= lo and hi <= 23.7 * RANGE[1] + 1e-4 and spread, (lo, hi)
    print(f"D45 cap range {lo:.3f}-{hi:.3f} Nm over {lim.shape[0]} envs", flush=True)


def train():
    # Design 118: D118_LOAD="RUN CHECKPOINT" resumes PPO from another run's checkpoint (default the paper policy, as before).
    LOAD = os.environ.get("D118_LOAD", "2026-10-01_10-38-36 model_4999.pt").split()
    print(f"D118 PPO start {LOAD[0]}/{LOAD[1]}", flush=True)
    # Design 81: D81_PPO_SEED changes the PPO seed for a replicate teacher (default 1 = every earlier design).
    # Design 85: D53_ITERS (the design-53 option name) changes the number of PPO iterations after model_4999 (default 240 = every earlier design).
    os.environ["GO1_MOTOR_DR"] = f"{RANGE[0]},{RANGE[1]}"
    os.environ["SIMDIST_COND"] = json.dumps({"motor_strength": 1.0})
    sys.argv = ["train_rl.py", "--task", "Go1DR", "--headless", "--num_envs", "128",
                "--seed", os.environ.get("D81_PPO_SEED", "1"), "--max_iterations", os.environ.get("D53_ITERS", "240"), "--resume", "True",
                "--load_run", LOAD[0], "--checkpoint", LOAD[1],
                "--logger", "tensorboard", "agent.save_interval=120"]
    print(f"D81 PPO seed {sys.argv[sys.argv.index('--seed') + 1]}", flush=True)
    print(f"D85 PPO iterations {sys.argv[sys.argv.index('--max_iterations') + 1]}", flush=True)
    import train_rl
    from simdist.rl import conditions
    original_cfg = conditions.apply_train_cfg
    original_wrapper = conditions.ConditionEnvWrapper

    def configure(cfg, condition):
        d37_expert.flat(cfg)
        assert cfg.events.motor_strength.params["strength_range"] == RANGE
        original_cfg(cfg, condition)

    def wrap(env, condition):
        # The reset event draws the caps, so check the range after the first reset, not at construction.
        wrapper = original_wrapper(env, condition)
        first_reset = wrapper.reset
        checked = []

        def reset(*args, **kwargs):
            out = first_reset(*args, **kwargs)
            if not checked:
                check_range(env)
                checked.append(True)
            return out
        wrapper.reset = reset
        return wrapper

    conditions.apply_train_cfg = configure
    conditions.ConditionEnvWrapper = wrap
    train_rl.main()
    train_rl.simulation_app.close()


def record(run, iteration):
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from simdist.data import data_recorder
    from simdist.rl.go1 import _add_motor_dr
    original = data_recorder.get_record_env_cfg

    def configure(system):
        cfg = d37_expert.flat(original(system))
        _add_motor_dr(cfg, RANGE)
        return cfg

    data_recorder.get_record_env_cfg = configure
    with initialize_config_dir(config_dir=paths.get_config_dir(), version_base=None):
        cfg = compose(config_name="generate_data", overrides=["system=go1", f"rl_run={run}", f"expert={iteration}",
                      "expert_prob=1.0", "non_experts=[]", "envs=32", "steps=2048", "seed=42"])
    rec = data_recorder.DataRecorder(app, OmegaConf.to_container(cfg, resolve=True))
    rec.env.reset()
    check_range(rec.env)
    rec.run()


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
