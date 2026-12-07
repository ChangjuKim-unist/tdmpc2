"""Use the existing SimDist PPO trainer, exporter and recorder in one calibrated flat environment."""
import argparse
import json
import os
import sys
from pathlib import Path

from simdist.utils import paths


def flat(cfg):
    import isaaclab.terrains as terrains
    g = cfg.scene.terrain.terrain_generator
    g.num_rows = g.num_cols = 1
    g.size = (20.0, 20.0)
    g.border_width = 80.0
    g.curriculum = False
    g.sub_terrains = {"plane": terrains.MeshPlaneTerrainCfg(proportion=1.0)}
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.curriculum.terrain_levels = None
    cfg.events.joint_stiffness_and_damping = None
    cfg.events.joint_friction = None
    cfg.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
    mat = cfg.events.physics_material.params
    mat["static_friction_range"] = mat["dynamic_friction_range"] = (0.8, 0.8)
    mat["restitution_range"] = (0.05, 0.05)
    return cfg


def verify_motor(env, alpha):
    import torch
    motor = env.unwrapped.scene["robot"].actuators["base_legs"]
    target = 23.7 * alpha
    torch.testing.assert_close(motor.effort_limit, torch.full_like(motor.effort_limit, target))
    print(f"D37 runtime cap {target:.3f} Nm", flush=True)


def train(alpha):
    os.environ["SIMDIST_COND"] = json.dumps({"motor_strength": alpha})
    sys.argv = ["train_rl.py", "--task", "Go1", "--headless", "--num_envs", "128",
                "--seed", "1", "--max_iterations", "240", "--resume", "True",
                "--load_run", "2026-10-01_10-38-36", "--checkpoint", "model_4999.pt",
                "--logger", "tensorboard", "agent.save_interval=120"]
    import train_rl
    from simdist.rl import conditions
    original_cfg = conditions.apply_train_cfg
    original_wrapper = conditions.ConditionEnvWrapper

    def configure(cfg, condition):
        flat(cfg)
        original_cfg(cfg, condition)

    def wrap(env, condition):
        verify_motor(env, alpha)
        return original_wrapper(env, condition)

    conditions.apply_train_cfg = configure
    conditions.ConditionEnvWrapper = wrap
    train_rl.main()
    train_rl.simulation_app.close()


def export(run):
    sys.argv = ["export_policies.py", "--task", "Go1Play", "--rl_run", run, "--headless"]
    import export_policies
    original = export_policies.parse_env_cfg
    export_policies.parse_env_cfg = lambda *a, **kw: flat(original(*a, **kw))
    export_policies.main()
    export_policies.simulation_app.close()


def record(alpha, run, iteration):
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from simdist.data import data_recorder
    from simdist.rl import conditions
    original = data_recorder.get_record_env_cfg

    def configure(system):
        cfg = flat(original(system))
        conditions.apply_train_cfg(cfg, {"motor_strength": alpha})
        return cfg

    data_recorder.get_record_env_cfg = configure
    with initialize_config_dir(config_dir=paths.get_config_dir(), version_base=None):
        cfg = compose(config_name="generate_data", overrides=["system=go1", f"rl_run={run}", f"expert={iteration}",
                      "expert_prob=1.0", "non_experts=[]", "envs=32", "steps=2048", "seed=42"])
    rec = data_recorder.DataRecorder(app, OmegaConf.to_container(cfg, resolve=True))
    verify_motor(rec.env, alpha)
    rec.run()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "export", "record"])
    p.add_argument("alpha", type=float, choices=[0.3, 0.4, 1.0])
    p.add_argument("--run")
    p.add_argument("--iteration", type=int)
    args = p.parse_args()
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    if args.stage == "train":
        train(args.alpha)
    elif args.stage == "export":
        export(args.run)
    else:
        record(args.alpha, args.run, args.iteration)
