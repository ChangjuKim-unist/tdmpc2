"""Label expert- and student-visited Go1 states at the identified torque cap."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from simdist.utils import paths

from d37_eval import install_start_variation


def install_pool(names, per_speed):
    """Design 93: env i (speeds outer, starts inner) is driven by student (i mod per_speed) mod len(names), so every student walks
    the same number of envs at both speeds and all students' visited states are labelled in one simulation."""
    import jax.numpy as jnp
    from simdist.control import student_prior as sp
    assert per_speed % len(names) == 0, (per_speed, names)
    base = sp.StudentPrior
    which = np.arange(2 * per_speed) % per_speed % len(names)

    class Pool:
        def __init__(self, name):
            self.members = [base(n) for n in names]
            m = self.members[0]
            assert all(o.scaler == m.scaler and (o.H, o.T, o.A) == (m.H, m.T, m.A) for o in self.members)
            self.H, self.T, self.A, self.cfg, self.scaler, self._sc, self.features = m.H, m.T, m.A, m.cfg, m.scaler, m._sc, m.features
            print(f"D93 pooled drivers {names}, env -> student {which.tolist()}", flush=True)

        def __call__(self, x):
            out = jnp.stack([m(x) for m in self.members])  # (students, N, T, A)
            return out[which, jnp.arange(out.shape[1])]

    sp.StudentPrior = Pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["dagger", "expert"])
    parser.add_argument("round", type=int, choices=range(1, 7))  # design 58 allows rounds 3-6
    parser.add_argument("student")
    parser.add_argument("--cap", default="0.3", help="Torque cap of the labelling simulator (design 43 adds 1.0 and 0.4; design 45 adds dr = per-reset U(0.3, 1.0); design 47 adds dr:lo,hi).")
    parser.add_argument("--world-model", default="d37_final:369920", help="Planner-input model; prior_only never plans with it.")
    args = parser.parse_args()
    dr = args.cap == "dr" or args.cap.startswith("dr:")
    # Design 47: "dr:lo,hi" draws the cap from U(lo, hi); plain "dr" keeps design 45's U(0.3, 1.0).
    dr_range = tuple(float(x) for x in args.cap[3:].split(",")) if args.cap.startswith("dr:") else (0.3, 1.0)
    assert len(dr_range) == 2 and 0.1 <= dr_range[0] < dr_range[1] <= 1.0, dr_range  # design 49 allows below 0.3
    cap = 1.0 if dr else float(args.cap)
    wm, wm_step = args.world_model.split(":")
    work = Path("/work")
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [sys.argv[0], "--headless"]
    import simulate_batch as batch
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    seed = 4100 + args.round
    seeds = [seed * 10 + i for i in range(int(os.environ.get("D93_ENV_SEEDS", "3")))]  # design 93: starts per speed (default 3 -> 6 envs)
    pool = [m for m in os.environ.get("D93_POOL", "").split(",") if m]  # design 93: students driving together, one per env group
    expert_run = (work / "rl_run.txt").read_text().strip()
    overrides = [f"model.checkpoint={wm}", f"model.step={wm_step}", "sim.terrain=plane",
                 f"sim.motor_strength={cap}", f"sim.seed={seed}", "sim.episode_length_s=20",
                 "batch.speeds=[0.3,0.6]", f"batch.seeds={seeds}", f"policy.rl_run={expert_run}",
                 f"policy.iteration={4998 + int(os.environ.get('D53_ITERS', '240'))}", "policy.use_as=act", "control.prior_only=true",
                 f"prior.student={args.student}"]
    with initialize_config_dir(config_dir=paths.get_config_dir(), version_base=None):
        cfg = compose(config_name="simulate_batch", overrides=overrides)
    variation = install_start_variation(batch)
    if pool:
        install_pool(pool, len(seeds))
    sim = batch.BatchSim(OmegaConf.to_container(cfg, resolve=True))
    try:
        state = sim.env.scene["robot"].data
        initial = np.concatenate([state.root_state_w.cpu().numpy(), state.joint_pos.cpu().numpy(),
                                  state.joint_vel.cpu().numpy()], axis=1).copy()
        np.testing.assert_allclose(sim.env.scene["robot"].actuators["base_legs"].effort_limit.cpu().numpy(),
                                   23.7 * cap, rtol=1e-6)
        caps_seen = []
        if dr:
            act = sim.env.scene["robot"].actuators["base_legs"]
            nominal = act.effort_limit.clone()
            gen = np.random.default_rng(seed)
            def draw(idx):
                scale = gen.uniform(*dr_range, size=len(idx))
                rows = torch.as_tensor(idx, dtype=torch.long, device=nominal.device)
                act.effort_limit[rows] = nominal[rows] * torch.as_tensor(scale, dtype=nominal.dtype, device=nominal.device)[:, None]
                caps_seen.extend(scale.tolist())
            draw(np.arange(sim.N))
            original_reset = sim.env._reset_idx
            def reset_with_cap(ids):
                out = original_reset(ids)
                draw(ids.cpu().numpy())
                return out
            sim.env._reset_idx = reset_with_cap
        assert sim.N == 2 * len(seeds) and sim.controller.T == 25 and abs(sim.env.step_dt - 0.02) < 1e-7
        quota = int(os.environ.get("D58_QUOTA", "1024"))  # design 58: labels per env (default 1024)
        tick_cap = 8000 * quota // 1024
        count = np.zeros(sim.N, dtype=int)
        features = np.empty((sim.N, quota, sim.student.cfg["in_dim"]), np.float32)
        labels = np.empty((sim.N, quota, sim.student.A), np.float32)
        driven = np.empty_like(labels)
        ticks = np.empty((sim.N, quota), dtype=np.int32)
        teacher = sim.rl_policy

        def label_and_drive(obs):
            x = sim.controller._model_inputs()
            expert_action = teacher(obs)
            if args.arm == "dagger":
                action = torch.from_numpy(np.array(sim.controller.run_control()[:, 0], copy=True)).to(obs.device)
            else:
                action = expert_action
            ids = np.flatnonzero((sim.steps_since_reset >= sim.reset_steps) & (count < quota))
            if len(ids):
                features[ids, count[ids]] = np.asarray(sim.student.features(x, sim.student._sc))[ids]
                labels[ids, count[ids]] = expert_action.cpu().numpy()[ids]
                driven[ids, count[ids]] = action.cpu().numpy()[ids]
                ticks[ids, count[ids]] = sim.total
                count[ids] += 1
            return action

        sim.rl_policy = label_and_drive
        while count.min() < quota and sim.total < tick_cap:
            previous = count.copy()
            sim.step()
            ids = np.flatnonzero(count > previous)
            np.testing.assert_array_equal(sim.last_action[ids], driven[ids, previous[ids]])
        assert count.min() == quota and np.isfinite(features).all() and np.isfinite(labels).all()
        assert np.all(np.diff(ticks, axis=1) > 0)
        with (work / "labels.partial").open("wb") as f:
            np.savez(f, features=features, labels=labels, driven=driven, ticks=ticks)
        (work / "labels.partial").replace(work / "labels.npz")
        result = dict(arm=args.arm, round=args.round, student=args.student, expert=expert_run,
                      iteration=4998 + int(os.environ.get('D53_ITERS', '240')), cap=args.cap, world_model=args.world_model, dr_caps=caps_seen, physics_seed=seed, initial=initial.tolist(),
                      reset_variation=variation, pairs=sim.pairs, count=count.tolist(),
                      total_ticks=sim.total, falls=sim.num_falls.tolist(),
                      pool=pool, teacher_driver_rmse=float(np.sqrt(np.mean((labels - driven)**2))))
        (work / "collection.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    finally:
        sim.env.close()
        batch.simulation_app.close()


if __name__ == "__main__":
    main()
