"""Design 65: the student's own record for the recovery threshold kappa, now under the evaluation's start variation
(design 40, at every reset) and with six seeds in one simulator (N = 12: six seeds x two speeds), at the identified fault
(D53_LEG, fixed leg or ALL and K_p scale), cap 1.0. Otherwise as d52_record.py: 150 s of controlled walking per env,
observations.npz in the identification-log format, one directory per env (s03_SEED, s06_SEED)."""
import argparse
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from simdist.utils import paths

import d37_eval
import d53_legpatch

SEEDS = 6


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("student")
    p.add_argument("seed", type=int, help="physics seed; the planner seeds are seed*10 + 0..5")
    p.add_argument("--active-seconds", type=float, default=150.0)
    args = p.parse_args()
    assert os.environ.get("D53_LEG") and not os.environ["D53_LEG"].startswith("dr")
    work = Path("/work")
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [sys.argv[0], "--headless"]
    import simulate_batch as batch
    assert d53_legpatch.install()
    variation = d37_eval.install_start_variation(batch)
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    goal = int(round(args.active_seconds / 0.02))
    seeds = [args.seed * 10 + i for i in range(SEEDS)]
    overrides = ["model.checkpoint=go1_paper", "model.step=368920", "sim.terrain=plane", "sim.motor_strength=1.0",
                 f"sim.seed={args.seed}", f"sim.total_steps={2 * goal + 2000}", "sim.episode_length_s=20",
                 "batch.speeds=[0.3,0.6]", f"batch.seeds={seeds}", "control.prior_only=true", f"prior.student={args.student}"]
    with initialize_config_dir(config_dir=paths.get_config_dir(), version_base=None):
        cfg = compose(config_name="simulate_batch", overrides=overrides)
    config = OmegaConf.to_container(cfg, resolve=True)
    (work / "record.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(config), resolve=True))
    sim = batch.BatchSim(config)
    try:
        np.testing.assert_allclose(sim.env.scene["robot"].actuators["base_legs"].effort_limit.cpu().numpy(), 23.7, rtol=1e-6)
        pairs = [(float(v), int(s)) for v, s in sim.pairs]
        assert sim.N == 2 * SEEDS and sorted({v for v, _ in pairs}) == [0.3, 0.6] and len(set(pairs)) == sim.N, sim.pairs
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
                print(f"D65 record tick {sim.total} active {active.tolist()} falls {sim.num_falls.tolist()}", flush=True)
        assert active.min() >= goal, active
        for i, (v, s) in enumerate(pairs):
            out = work / f"{'s03' if v == 0.3 else 's06'}_{s}"
            out.mkdir(exist_ok=True)
            np.savez_compressed(out / "observations.npz", **{k: np.stack(x)[:, i] for k, x in rows.items()})
            (out / "summary.txt").write_text(f"student={args.student} leg={os.environ['D53_LEG']} seed={s} speed={v} "
                                             f"variation={variation} ticks={sim.total} active={int(active[i])} "
                                             f"falls={int(sim.num_falls[i])} episodes={int(sim.num_resets[i])}\n")
        print("D65 record complete", flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        sim.env.close()
        batch.simulation_app.close()


if __name__ == "__main__":
    main()
