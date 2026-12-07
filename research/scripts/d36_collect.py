"""Collect one Go1 rollout from SimDist and align control rows with Isaac physics substeps."""
import argparse
import copy
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "collect"])
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--speed", type=float, choices=[0.3, 0.6], default=0.3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, help="total control ticks, including reset settling")
    parser.add_argument("--active-seconds", type=float, help="stop after this much controlled walking time")
    args = parser.parse_args()
    if not 0.3 <= args.alpha <= 1.0:
        parser.error("--alpha must be in [0.3, 1.0]")
    if args.active_seconds is not None and (not math.isfinite(args.active_seconds) or args.active_seconds <= 0):
        parser.error("--active-seconds must be finite and positive")
    if args.mode == "collect" and args.active_seconds is None and args.steps is None:
        args.active_seconds = 150.0  # half a five-minute log, for one of the two speeds
    if args.steps is None and args.active_seconds is not None:
        args.steps = 25 + 2 * math.ceil(50 * args.active_seconds)
    elif args.steps is None:
        args.steps = 90
    if args.active_seconds is not None and 25 + math.ceil(50 * args.active_seconds) > args.steps:
        parser.error("--steps cannot accommodate the requested active time and initial settling")
    if args.steps <= 25 or args.seed < 0 or args.seed >= 2**31:
        parser.error("need >25 control ticks and a seed in [0, 2^31)")
    return args


def run(args):
    from simdist.utils import paths

    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [sys.argv[0], "--headless"]
    import simulate_batch as batch
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from simdist.rl.go1 import EFFORT_LIMIT
    from simdist.rl.go2 import JOINT_NAMES

    out = Path("/output")
    overrides = [
        "model.checkpoint=go1_paper", "model.step=368920", "sim.terrain=plane",
        f"sim.seed={args.seed}", f"sim.total_steps={args.steps}", f"sim.motor_strength={args.alpha}",
        f"batch.seeds=[{args.seed}]", f"batch.speeds=[{args.speed}]", "output.csv=/output/baseline.csv",
        "output.condition=torque_cap",
    ]
    if args.mode == "smoke":
        overrides += ["control.num_samples=32", "control.num_elites=8", "control.iterations=1"]
    with initialize_config_dir(config_dir=paths.get_config_dir(), version_base=None):
        cfg = compose(config_name="simulate_batch", overrides=overrides)
    config = OmegaConf.to_container(cfg, resolve=True)
    (out / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    sim = batch.BatchSim(config)
    try:
        motor = sim.env.scene["robot"].actuators["base_legs"]
        order = [motor.joint_names.index(name) for name in JOINT_NAMES]
        physics_dt = sim.env.physics_dt
        control_dt = sim.env.step_dt
        decimation = sim.env.cfg.decimation
        if not np.isclose(control_dt, 0.02) or not np.isclose(physics_dt * decimation, control_dt):
            raise ValueError(f"unexpected physics/control period: {physics_dt}, {control_dt}")
        if not torch.allclose(motor.effort_limit, torch.full_like(motor.effort_limit, args.alpha * EFFORT_LIMIT)):
            raise ValueError("runtime motor limits disagree with the selected torque cap")
        # Reuse the exact DC torque-speed law. The shadow shares the velocity buffer but
        # owns its nominal limit. Only the real motor's compute() writes the simulation.
        nominal = copy.copy(motor)
        nominal.effort_limit = torch.full_like(motor.effort_limit, EFFORT_LIMIT)
        original_compute = motor.compute
        samples = []
        names = ("q", "dq", "target_rad", "raw_nm", "nominal_nm", "applied_nm")

        def record_compute(control_action, joint_pos, joint_vel):
            target = control_action.joint_positions
            result = original_compute(control_action, joint_pos, joint_vel)
            normal_effort = nominal._clip_effort(motor.computed_effort)
            values = (joint_pos, joint_vel, target, motor.computed_effort, normal_effort, motor.applied_effort)
            samples.append(torch.stack(values)[:, 0, order])
            return result

        motor.compute = record_compute
        action_term = sim.env.action_manager.get_term("joint_pos")
        steps = args.steps
        prop, ext = sim.get_obs()
        obs = {
            "proprio": np.empty((steps, prop.shape[-1]), np.float32),
            "extero": np.empty((steps, ext.shape[-1]), np.float32),
            "actions": np.empty((steps, 12), np.float32),
            "commands": np.empty((steps, 3), np.float32),
            "episode": np.empty(steps, np.int64), "settling": np.empty(steps, bool),
            "reset_after": np.empty(steps, bool), "fall_after": np.empty(steps, bool),
            "time_s": np.arange(steps) * control_dt,
        }
        torque = np.empty((steps, decimation, len(names), len(order)), np.float32)
        active_ticks = 0
        goal_ticks = None if args.active_seconds is None else math.ceil(args.active_seconds / control_dt)
        for step in range(steps):
            if not batch.simulation_app.is_running():
                raise RuntimeError(f"simulator stopped early at tick {step}")
            prop, ext = sim.get_obs()
            obs["proprio"][step], obs["extero"][step] = prop[0], ext[0]
            settling = sim.steps_since_reset[0] < sim.reset_steps
            obs["settling"][step] = settling
            obs["commands"][step] = 0 if settling else sim.cmd_manager.get_command("base_velocity")[0].cpu().numpy()
            episode = sim.num_resets[0]
            falls = sim.num_falls[0]
            obs["episode"][step] = episode
            samples.clear()
            sim.step()
            reset_after = sim.num_resets[0] != episode
            # Isaac Lab writes actuator buffers once more after _reset_idx, immediately
            # before sim.forward(). That final write does not advance the physics clock.
            expected_calls = decimation + int(reset_after)
            if len(samples) != expected_calls:
                raise ValueError(f"expected {expected_calls} motor calls at tick {step}, got {len(samples)}")
            torque[step] = torch.stack(samples[:decimation]).cpu().numpy()
            obs["actions"][step] = sim.last_action[0]
            obs["reset_after"][step] = reset_after
            obs["fall_after"][step] = sim.num_falls[0] != falls
            active_ticks += int(not settling)
            if (step + 1) % 500 == 0:
                print(f"D36 tick={step+1} active_s={active_ticks*control_dt:.1f} falls={sim.num_falls[0]}", flush=True)
            if goal_ticks is not None and active_ticks >= goal_ticks:
                break
        obs = {key: values[:sim.total] for key, values in obs.items()}
        torque = torque[:sim.total]
        motor.compute = original_compute
        sim.report()
        np.savez_compressed(out / "observations.npz", **obs)
        np.savez_compressed(out / "physics.npz", joint_names=JOINT_NAMES,
                            nominal_limit_nm=EFFORT_LIMIT,
                            stiffness=motor.stiffness[0, order].cpu().numpy(),
                            damping=motor.damping[0, order].cpu().numpy(),
                            action_scale=float(action_term.cfg.scale),
                            action_offset=action_term._offset[0].cpu().numpy(),
                            time_s=obs["time_s"][:, None] + np.arange(decimation) * physics_dt,
                            **{name: torque[:, :, i] for i, name in enumerate(names)})
        from d36_validate import validate
        summary = validate(out, args.alpha)
        summary.update(mode=args.mode, alpha=args.alpha, seed=args.seed, speed_m_s=args.speed,
                       requested_active_seconds=args.active_seconds,
                       checkpoint="go1_paper/368920", proprio_fields=list(sim.proprio_obs_names),
                       config_sha256=hashlib.sha256((out / "config.yaml").read_bytes()).hexdigest())
        if goal_ticks is not None and active_ticks < goal_ticks:
            (out / "incomplete.json").write_text(json.dumps(summary, indent=2) + "\n")
            raise RuntimeError("active-time budget not reached before --steps; partial log retained")
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print("D36 COMPLETE", summary, flush=True)
    except Exception:
        # Kit may terminate the interpreter during close(), before Python prints this.
        traceback.print_exc()
        raise
    finally:
        sim.env.close()
        batch.simulation_app.close()


if __name__ == "__main__":
    run(parse_args())
