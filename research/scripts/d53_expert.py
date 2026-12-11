"""Design 53: the design-37 expert pipeline (PPO 240 iterations from the nominal checkpoint, export, record) at the nominal
torque cap with the one-leg K_p fault of D53_LEG applied in every environment (d53_legpatch)."""
import argparse
import json
import os
import sys
from pathlib import Path

from simdist.utils import paths

import d37_expert
import d53_legpatch


def task_matched(cfg):
    """Design 61 option (D61_TASK=1): the evaluation's straight feedback command in training and recording; off by default."""
    if os.environ.get("D61_TASK", "0") == "1":
        import d61_task
        d61_task.apply(cfg)
    return cfg


def train():
    assert os.environ.get("D53_LEG")
    argv = ["train_rl.py", "--task", "Go1", "--headless", "--num_envs", "128", "--seed", "1", "--max_iterations", os.environ.get("D53_ITERS", "240"),
            "--resume", "True", "--load_run", "2026-10-01_10-38-36", "--checkpoint", "model_4999.pt",
            "--logger", "tensorboard", "agent.save_interval=120"]
    os.environ["SIMDIST_COND"] = json.dumps({"motor_strength": 1.0})
    sys.argv = list(argv)
    import train_rl  # starts the Isaac app and leaves only the hydra arguments in sys.argv
    d53_legpatch.install()
    if os.environ.get("D62_HOLD", "0") == "1":  # design 62 option: the evaluation's 25-step zero-action hold after resets (training only)
        import d62_hold
        d62_hold.install()
    from simdist.rl import conditions
    original_cfg = conditions.apply_train_cfg
    original_wrapper = conditions.ConditionEnvWrapper

    def configure(cfg, condition):  # as d37_expert.train(1.0)
        d37_expert.flat(cfg)
        original_cfg(cfg, condition)
        task_matched(cfg)

    def wrap(env, condition):
        d37_expert.verify_motor(env, 1.0)
        return original_wrapper(env, condition)

    conditions.apply_train_cfg = configure
    conditions.ConditionEnvWrapper = wrap
    train_rl.main()
    train_rl.simulation_app.close()


def record(run, iteration):
    assert os.environ.get("D53_LEG")
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app
    d53_legpatch.install()
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from simdist.data import data_recorder
    from simdist.rl import conditions
    original = data_recorder.get_record_env_cfg

    def configure(system):
        cfg = d37_expert.flat(original(system))
        conditions.apply_train_cfg(cfg, {"motor_strength": 1.0})
        return task_matched(cfg)

    data_recorder.get_record_env_cfg = configure
    with initialize_config_dir(config_dir=paths.get_config_dir(), version_base=None):
        cfg = compose(config_name="generate_data", overrides=["system=go1", f"rl_run={run}", f"expert={iteration}",
                      "expert_prob=1.0", "non_experts=[]", "envs=32", "steps=2048", "seed=42"])
    rec = data_recorder.DataRecorder(app, OmegaConf.to_container(cfg, resolve=True))
    d37_expert.verify_motor(rec.env, 1.0)
    rec.run()
    print(f"D53 record draws: {len(d53_legpatch.LOG)}", flush=True)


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
