"""Design 54: full IRG-v7 on the one-leg K_p fault (FL, K_p = 0) on Go1 logs 36-41, with the DR student, the four T1
comparators and the fault-free (repaired) diagnostic. The fault is applied through d53_legpatch (D53_LEG) per arm."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from simdist.utils import paths

import d37_eval
import d42_eval
import d53_legpatch
import leg_fault

LOGS = (36, 37, 38, 39, 40, 41)
SEED = {log: 71 + i for i, log in enumerate(LOGS)}
ARMS = ("irg7", "irg7_repaired", "dr_student", "dr_student_repaired", "ft", "fallback", "nominal_student", "nominal_mppi")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(arm, log):
    """Return (guarded, student name, gains, controller) for an arm on a log, following the identification result."""
    if arm.startswith("dr_student"):
        return False, f"d53_dr_{SEED[log]}", None, None
    if arm == "nominal_student":
        return False, f"d43_nom_{71 + LOGS.index(log) % 3}", None, None
    if arm in ("ft", "fallback"):
        return False, None, None, arm
    if arm == "nominal_mppi":
        return False, None, None, None
    est = json.loads(Path(f"/study/logs/test_{log}/estimate.json").read_text())
    if not est["accepted"]:
        return True, None, None, "fallback"
    return True, f"d54_ndr_{SEED[log]}", leg_fault.gain_vector(est["estimated_leg"], est["estimated_k"]).tolist(), "fallback"


def configure(arm, log, guarded, name, gains, controller):
    def inner(batch, cfg):
        alpha = float(cfg["sim"]["motor_strength"])
        finish = d42_eval.configure_controller(controller, log)(batch, cfg) if controller else None
        hooks, info = [], dict(student=name, guard_gains=gains)
        if guarded and name is not None:
            import jax.numpy as jnp
            from simdist.control.student_prior import StudentPrior, students_dir
            from d54_switch import LegRepairSwitch

            consensus = batch.BatchedMppiController
            info["student_sha256"] = digest(Path(students_dir()) / name / "params.pkl")

            class Guarded(consensus):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    model_cfg = kwargs["model_cfg"] if "model_cfg" in kwargs else args[1]
                    self.student = StudentPrior(name)
                    self.guard = LegRepairSwitch(self.model, model_cfg, self.N, gains)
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

            def warm(sim):
                if "warm_start" in info:
                    return
                info["calibration"] = sim.controller.guard.calibrate([Path("/fault/s03"), Path("/fault/s06")])
                info["repair_calibration"] = sim.controller.guard.calibrate_repair([Path("/own/s03"), Path("/own/s06")])
                starts = []
                for speed, d in ((0.3, "/fault/s03"), (0.6, "/fault/s06")):
                    rows = [i for i, (v, _) in enumerate(sim.pairs) if abs(float(v) - speed) < 1e-6]
                    starts.append(dict(speed=speed, rows=rows, **sim.controller.guard.warm_start(rows, Path(d))))
                assert sorted(r for s in starts for r in s["rows"]) == list(range(sim.N))
                info["warm_start"] = starts
                info["decision"] = sim.controller.guard.decide()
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
            result = dict(method=arm, log_id=log, quality=dict(
                action_change=(stats["dact"] / np.maximum(stats["dact_n"], 1)).tolist(),
                torque_abs=(stats["torque"] / k).tolist(), torque_at_cap=(stats["sat"] / k).tolist(),
                roll_pitch_rate_rms=np.sqrt(stats["ang"] / k).tolist(), steps=stats["steps"].tolist()))
            if finish is not None:
                result["controller"] = finish(sim)
            if guarded and name is not None:
                g = sim.controller.guard
                result["guard"] = dict(info, **{k: getattr(g, k).tolist() for k in ("active", "eligible", "selected", "changes",
                                                                                      "tripped", "trip_tick", "live_n")})
            else:
                result["guard"] = info
            return result
        return done
    return inner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("log_id", type=int, choices=LOGS)
    args = parser.parse_args()
    repaired = args.arm.endswith("_repaired")
    if repaired:
        os.environ.pop("D53_LEG", None)
    else:
        os.environ["D53_LEG"] = "FL:0"
    guarded, name, gains, controller = plan(args.arm, args.log_id)
    argv = ["nominal" if args.arm == "nominal_mppi" else "baseline", "planner_eval", "--actual-alpha", "1.0", "--vary-start",
            "--starts", "6", "--physics-seed", str(6800 + args.log_id), "--seed-start", str(6800 + 10 * args.log_id)]
    if not guarded and name is not None:
        argv += ["--policy-mode", "student_only", "--student-name", name]
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [sys.argv[0], "--headless"]
    import simulate_batch  # noqa: F401  (starts the Isaac app before the leg patch)
    assert bool(d53_legpatch.install()) != repaired
    sys.argv = [sys.argv[0]] + argv
    d37_eval.main(configure(args.arm, args.log_id, guarded, name, gains, controller))


if __name__ == "__main__":
    main()
