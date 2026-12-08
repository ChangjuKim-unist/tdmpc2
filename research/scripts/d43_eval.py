"""Design 43: Go1 IRG-v2 (DAgger student behind a persistent, log-initialized guard) and its comparators."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

import d37_eval
import d42_eval

SEED = {12: 71, 13: 72, 14: 73}
STUDENT_ARMS = {"ungated": "est", "nominal_student": "nom", "oracle_student": "orc"}
MPPI_ARMS = {"ft": "ft", "fallback": "fallback", "nominal_mppi": "nominal", "irg2": "fallback", "perbout": "fallback"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure(arm, log_id):
    def inner(batch, cfg):
        alpha = float(cfg["sim"]["motor_strength"])
        finish = d42_eval.configure_controller(MPPI_ARMS[arm], log_id)(batch, cfg) if arm in MPPI_ARMS else None
        hooks, info = [], {}
        if arm in ("irg2", "perbout"):
            import jax.numpy as jnp
            from simdist.control.student_prior import StudentPrior, students_dir
            from d42_switch import LossSwitch
            from d43_switch import PersistentSwitch
            consensus = batch.BatchedMppiController
            name = f"d43_est_{SEED[log_id]}"
            info.update(student=name, student_sha256=digest(Path(students_dir())/name/"params.pkl"))

            class Guarded(consensus):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    model_cfg = kwargs["model_cfg"] if "model_cfg" in kwargs else args[1]
                    self.student = StudentPrior(name)
                    self.guard = (PersistentSwitch if arm == "irg2" else LossSwitch)(self.model, model_cfg, self.N, .3)
                    self.walking = np.zeros(self.N, bool)

                def run_control(self):
                    use = self.guard.choose(self, self.walking)
                    result = np.asarray(super().run_control(), np.float32)
                    if use.any():
                        plan = np.asarray(self.student(self._model_inputs()), np.float32)
                        mask = use[:, None, None]
                        result = np.where(mask, plan, result).astype(np.float32)
                        self.state = self.state.replace(mean=jnp.asarray(np.where(mask, plan, np.asarray(self.state.mean))))
                    return result

            batch.BatchedMppiController = Guarded
            if arm == "irg2":
                def warm(sim):
                    if "warm_start" in info:
                        return
                    starts = []
                    for speed, d in ((0.3, "/fault/s03"), (0.6, "/fault/s06")):
                        rows = [i for i, (v, _) in enumerate(sim.pairs) if abs(float(v) - speed) < 1e-6]
                        starts.append(dict(speed=speed, rows=rows, **sim.controller.guard.warm_start(rows, Path(d))))
                    assert sorted(r for s in starts for r in s["rows"]) == list(range(sim.N))
                    info["warm_start"] = starts
                hooks.append(warm)

        stats = {}
        original = batch.BatchSim.step

        def step(sim):
            for hook in hooks:
                hook(sim)
            walking = sim.steps_since_reset >= sim.reset_steps
            sim.controller.walking = walking
            before = sim.last_action.copy()
            out = original(sim)
            if not stats:
                stats.update({k: np.zeros(sim.N) for k in ("steps", "dact", "dact_n", "torque", "sat", "ang")})
                stats["prev"] = np.zeros(sim.N, bool)
            ok = walking & (sim.steps_since_reset != 0)
            both = ok & stats["prev"]
            stats["dact"][both] += np.linalg.norm(sim.last_action - before, axis=1)[both]
            stats["dact_n"] += both
            data = sim.env.scene["robot"].data
            tau = np.abs(data.applied_torque.cpu().numpy())
            w = data.root_ang_vel_b.cpu().numpy()
            stats["torque"][ok] += tau.mean(1)[ok]
            stats["sat"][ok] += (tau >= 0.999 * 23.7 * alpha).mean(1)[ok]
            stats["ang"][ok] += (w[:, 0]**2 + w[:, 1]**2)[ok]
            stats["steps"] += ok
            stats["prev"] = ok
            return out

        batch.BatchSim.step = step

        def done(sim):
            k = np.maximum(stats["steps"], 1)
            result = dict(method=arm, log_id=log_id, quality=dict(
                action_change=(stats["dact"] / np.maximum(stats["dact_n"], 1)).tolist(),
                torque_abs=(stats["torque"] / k).tolist(), torque_at_cap=(stats["sat"] / k).tolist(),
                roll_pitch_rate_rms=np.sqrt(stats["ang"] / k).tolist(), steps=stats["steps"].tolist()))
            if finish is not None:
                result["controller"] = finish(sim)
            if arm in ("irg2", "perbout"):
                g = sim.controller.guard
                result["guard"] = dict(info, **{k: getattr(g, k).tolist() for k in ("active", "eligible", "selected", "changes")})
            return result
        return done
    return inner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="job", required=True)
    e = sub.add_parser("eval")
    e.add_argument("arm", choices=sorted(set(MPPI_ARMS) | set(STUDENT_ARMS)))
    e.add_argument("log_id", type=int, choices=sorted(SEED))
    v = sub.add_parser("validate")
    v.add_argument("arm", choices=["baseline", "student"])
    v.add_argument("block", type=int, choices=[1, 2])
    v.add_argument("log_id", type=int, choices=sorted(SEED))
    args = parser.parse_args()
    if args.job == "validate":
        argv = ["baseline", "planner_eval", "--actual-alpha", "0.3", "--vary-start",
                "--physics-seed", str(6210 + args.block), "--seed-start", str(6200 + 10 * args.block)]
        if args.arm == "student":
            argv += ["--policy-mode", "student_only", "--student-name", f"d43_est_{SEED[args.log_id]}"]
        sys.argv = [sys.argv[0]] + argv
        return d37_eval.main(configure(args.arm if args.arm == "student" else "validate_baseline", args.log_id))
    argv = ["nominal" if args.arm == "nominal_mppi" else "baseline", "planner_eval", "--actual-alpha", "0.4", "--vary-start",
            "--physics-seed", str(6400 + args.log_id), "--seed-start", str(6400 + 10 * args.log_id)]
    if args.arm in STUDENT_ARMS:
        argv += ["--policy-mode", "student_only", "--student-name", f"d43_{STUDENT_ARMS[args.arm]}_{SEED[args.log_id]}"]
    sys.argv = [sys.argv[0]] + argv
    d37_eval.main(configure(args.arm, args.log_id))


if __name__ == "__main__":
    main()
