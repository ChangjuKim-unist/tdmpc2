"""Design 51: IRG-v6 = IRG-v5 (design 49) plus a one-way repair check in the guard, at actual cap 30% and 100% on logs 24-29;
also the consensus fallback alone at 100% (diagnostic). Same starts, planner seeds and students as design 49."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import d37_eval
import d42_eval

LOGS = (24, 25, 26, 27, 28, 29)
SEED = {log: 71 + i for i, log in enumerate(LOGS)}
ARMS = ("irg6", "irg6_repaired", "fallback_repaired")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(arm, log):
    """Return (guarded, student name, guard cap) for an arm on a log, following the identification result."""
    if arm == "fallback_repaired":
        return False, None, None
    ident = {r["name"]: r for r in json.loads(Path("/study/calibration.json").read_text())["test"]}[f"test_{log}"]
    if not ident["accepted"]:
        return True, None, None
    return True, f"d49_ndr_{SEED[log]}", float(ident["retrain_cap"])


def configure(arm, log, guarded, name, alpha_guard):
    def inner(batch, cfg):
        alpha = float(cfg["sim"]["motor_strength"])
        finish = d42_eval.configure_controller("fallback", log)(batch, cfg) if guarded or arm == "fallback_repaired" else None
        hooks, info = [], dict(student=name, guard_cap=alpha_guard)
        if guarded and name is not None:
            import jax.numpy as jnp
            from simdist.control.student_prior import StudentPrior, students_dir
            from d51_switch import RepairSwitch

            consensus = batch.BatchedMppiController
            info["student_sha256"] = digest(Path(students_dir()) / name / "params.pkl")

            class Guarded(consensus):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    model_cfg = kwargs["model_cfg"] if "model_cfg" in kwargs else args[1]
                    self.student = StudentPrior(name)
                    self.guard = RepairSwitch(self.model, model_cfg, self.N, alpha_guard)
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
                info["repair_calibration"] = sim.controller.guard.calibrate_repair([Path("/fault/s03"), Path("/fault/s06")])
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
    guarded, name, alpha_guard = plan(args.arm, args.log_id)
    cap = "1.0" if args.arm.endswith("_repaired") else "0.3"
    argv = ["baseline", "planner_eval", "--actual-alpha", cap, "--vary-start", "--starts", "6",
            "--physics-seed", str(6800 + args.log_id), "--seed-start", str(6800 + 10 * args.log_id)]
    if not guarded and name is not None:
        argv += ["--policy-mode", "student_only", "--student-name", name]
    sys.argv = [sys.argv[0]] + argv
    d37_eval.main(configure(args.arm, args.log_id, guarded, name, alpha_guard))


if __name__ == "__main__":
    main()
