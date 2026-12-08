"""Evaluate fixed-time Go1 trials with paired initial states, excluding teleport/reset motion."""
import argparse
import json
import sys
import traceback
from pathlib import Path
import numpy as np

from simdist.utils import paths


def install_start_variation(batch):
    original_env_cfg = batch.get_sim_env_cfg
    variation = {"pose_range": {"roll": [-0.04, 0.04], "pitch": [-0.04, 0.04], "yaw": [-0.08, 0.08]},
                 "velocity_range": {"x": [-0.06, 0.06], "y": [-0.06, 0.06]}}

    def varied_env_cfg(system):
        env_cfg = original_env_cfg(system)
        for key, ranges in variation.items():
            env_cfg.events.reset_base.params[key].update({k: tuple(v) for k, v in ranges.items()})
        return env_cfg

    batch.get_sim_env_cfg = varied_env_cfg
    return variation


def main(configure=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("baseline", "nominal", "oracle", "estimated"))
    p.add_argument("stage", choices=("expert_eval", "planner_eval"))
    p.add_argument("--actual-alpha", type=float, choices=(0.3, 0.4, 1.0), default=0.4)
    p.add_argument("--physics-seed", type=int, default=3101)
    p.add_argument("--seed-start", type=int, default=101)
    p.add_argument("--vary-start", action="store_true", help="Sample a small root pose and velocity perturbation at every reset.")
    p.add_argument("--policy-mode", choices=("default", "prior_only", "prior_init", "student_only", "student_planner"), default="default")
    p.add_argument("--student-name", default="d39_student")
    p.add_argument("--starts", type=int, default=3, help="Planner seeds (start states) per speed; design 46 uses 6.")
    args = p.parse_args()
    work = Path("/work")
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [sys.argv[0], "--headless"]
    import simulate_batch as batch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    expert = args.stage == "expert_eval"
    adapted = args.arm != "baseline"
    wm = "d37_final" if adapted and not expert else "go1_paper"
    updates = 369920 if wm == "d37_final" else 368920
    overrides = [f"model.checkpoint={wm}", f"model.step={updates}", "sim.terrain=plane",
                 f"sim.motor_strength={args.actual_alpha}", f"sim.seed={args.physics_seed}", "sim.total_steps=1000", "sim.episode_length_s=20",
                 "batch.speeds=[0.3,0.6]", "batch.seeds=[" + ",".join(str(args.seed_start + k) for k in range(args.starts)) + "]"]
    if expert and args.policy_mode != "default":
        p.error("planner overrides require planner_eval")
    if args.policy_mode in ("prior_only", "student_only"):
        overrides.append("control.prior_only=true")
    if args.policy_mode == "prior_init":
        overrides.append("control.init_mode=prior")
    if args.policy_mode in ("student_only", "student_planner"):
        overrides.append(f"prior.student={args.student_name}")
    if expert:
        run = (work / "rl_run.txt").read_text().strip() if adapted else "2026-10-01_10-38-36"
        overrides.extend([f"policy.rl_run={run}", f"policy.iteration={5238 if adapted else 4999}"])
    with initialize_config_dir(config_dir=paths.get_config_dir(), version_base=None):
        cfg = compose(config_name="simulate_batch", overrides=overrides)
    config = OmegaConf.to_container(cfg, resolve=True)
    assert not config["control"]["err_switch"]["enabled"] and not config["control"]["robust"]["enabled"]
    extension = configure(batch, config) if configure else None
    (work / f"{args.stage}.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(config), resolve=True))
    variation = install_start_variation(batch) if args.vary_start else None
    sim = batch.BatchSim(config)
    try:
        state = sim.env.scene["robot"].data
        initial = np.concatenate([state.root_state_w.cpu().numpy(), state.joint_pos.cpu().numpy(),
                                  state.joint_vel.cpu().numpy()], axis=1).copy()
        np.testing.assert_allclose(sim.env.scene["robot"].actuators["base_legs"].effort_limit.cpu().numpy(),
                                   23.7 * args.actual_alpha, rtol=1e-6)
        assert sim.controller.T == 25 and abs(sim.env.step_dt - 0.02) < 1e-7
        dx = np.zeros(sim.N, np.float64)
        active_ticks = np.zeros(sim.N, int)
        falls = np.zeros(sim.N, int)
        first_controlled_done = np.zeros(sim.N, bool)
        first_controlled_ticks = np.zeros(sim.N, int)
        first_controlled_return = np.zeros(sim.N, np.float64)
        pre_reset_x = np.full(sim.N, np.nan)
        original_reset = sim.env._reset_idx

        def save_reset_positions(ids):
            idx = ids.cpu().numpy()
            pre_reset_x[idx] = sim.root_x()[idx]
            return original_reset(ids)

        sim.env._reset_idx = save_reset_positions
        for i in range(1000):
            active = sim.steps_since_reset >= sim.reset_steps
            x = sim.root_x()
            prior_falls = sim.num_falls.copy()
            prior_reward = sim.run_reward.copy()
            pre_reset_x.fill(np.nan)
            sim.step()
            first_controlled = active & ~first_controlled_done
            first_controlled_ticks += first_controlled
            first_controlled_return[first_controlled] += (sim.run_reward - prior_reward)[first_controlled]
            first_controlled_done |= first_controlled & (sim.steps_since_reset == 0)
            end = np.where(np.isfinite(pre_reset_x), pre_reset_x, sim.root_x())
            dx[active] += (end - x)[active]
            active_ticks += active
            falls[active] += (sim.num_falls - prior_falls)[active]
            if (i + 1) % 250 == 0:
                print(f"D37 evaluation tick {i+1}/1000", flush=True)
        rows = []
        for i, (speed, seed) in enumerate(sim.pairs):
            rows.append(dict(speed=float(speed), planner_seed=int(seed), first_return=float(sim.first_reward[i]),
                             first_ticks=int(sim.first_len[i]), active_falls=int(falls[i]), total_falls=int(sim.num_falls[i]),
                             first_controlled_ticks=int(first_controlled_ticks[i]),
                             first_controlled_return=float(first_controlled_return[i]),
                             first_controlled_ended=bool(first_controlled_done[i]),
                             active_return=float(sim.run_reward[i]),
                             active_seconds=float(active_ticks[i] * sim.env.step_dt), displacement_m=float(dx[i]),
                             initial=initial[i].tolist()))
        result = dict(arm=args.arm, stage=args.stage, physics_seed=args.physics_seed, actual_alpha=args.actual_alpha,
                      horizon=sim.controller.T, ticks=sim.total, rows=rows)
        if extension is not None:
            result["protocol"] = extension(sim)
        if variation is not None:
            result["reset_variation"] = variation
        output = work / f"{args.stage}.json"
        temp = output.with_suffix(".partial")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temp.replace(output)
        print(f"D37 evaluation complete: {args.arm} {args.stage}", flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        sim.env.close()
        batch.simulation_app.close()


if __name__ == "__main__":
    main()
