"""Design 52: record the student walking alone in simulation at the estimated cap (no real data), two speeds,
150 s of controlled walking each, in the format of the identification logs (observations.npz per speed)."""
import argparse
import sys
import traceback
from pathlib import Path

import numpy as np

from simdist.utils import paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("student")
    p.add_argument("cap", type=float)
    p.add_argument("seed", type=int)
    p.add_argument("--active-seconds", type=float, default=150.0)
    args = p.parse_args()
    work = Path("/work")
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [sys.argv[0], "--headless"]
    import simulate_batch as batch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    goal = int(round(args.active_seconds / 0.02))
    overrides = ["model.checkpoint=go1_paper", "model.step=368920", "sim.terrain=plane", f"sim.motor_strength={args.cap}",
                 f"sim.seed={args.seed}", f"sim.total_steps={2 * goal + 2000}", "sim.episode_length_s=20",
                 "batch.speeds=[0.3,0.6]", f"batch.seeds=[{args.seed}]", "control.prior_only=true", f"prior.student={args.student}"]
    with initialize_config_dir(config_dir=paths.get_config_dir(), version_base=None):
        cfg = compose(config_name="simulate_batch", overrides=overrides)
    config = OmegaConf.to_container(cfg, resolve=True)
    (work / "record.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(config), resolve=True))
    sim = batch.BatchSim(config)
    try:
        np.testing.assert_allclose(sim.env.scene["robot"].actuators["base_legs"].effort_limit.cpu().numpy(), 23.7 * args.cap, rtol=1e-6)
        speeds = [float(v) for v, _ in sim.pairs]
        assert sim.N == 2 and sorted(speeds) == [0.3, 0.6], sim.pairs
        rows = {k: [] for k in ("proprio", "extero", "actions", "commands", "episode", "settling", "fall_after")}
        active = np.zeros(sim.N, int)
        while active.min() < goal and sim.total < 2 * goal + 2000:
            prop, ext = sim.get_obs()
            settling = sim.steps_since_reset < sim.reset_steps
            cmd = sim.cmd_manager.get_command("base_velocity").cpu().numpy().copy()
            cmd[settling] = 0
            episode = sim.num_resets.copy()
            falls = sim.num_falls.copy()
            sim.step()
            rows["proprio"].append(np.asarray(prop, np.float32).copy())
            rows["extero"].append(np.asarray(ext, np.float32).copy())
            rows["actions"].append(np.asarray(sim.last_action, np.float32).copy())
            rows["commands"].append(cmd.astype(np.float32))
            rows["episode"].append(episode)
            rows["settling"].append(settling.copy())
            rows["fall_after"].append(sim.num_falls != falls)
            active += ~settling
            if sim.total % 1000 == 0:
                print(f"D52 record tick {sim.total} active {active.tolist()} falls {sim.num_falls.tolist()}", flush=True)
        assert active.min() >= goal, active
        for i, v in enumerate(speeds):
            out = work / ("s03" if v == 0.3 else "s06")
            out.mkdir(exist_ok=True)
            np.savez_compressed(out / "observations.npz", **{k: np.stack(x)[:, i] for k, x in rows.items()})
            (out / "summary.txt").write_text(f"student={args.student} cap={args.cap} seed={args.seed} speed={v} "
                                             f"ticks={sim.total} active={int(active[i])} falls={int(sim.num_falls[i])}\n")
        print("D52 record complete", flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        sim.env.close()
        batch.simulation_app.close()


if __name__ == "__main__":
    main()
