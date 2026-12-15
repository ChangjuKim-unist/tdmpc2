"""Design 81 pilot (unregistered; copy of d79_eval.py with D81P_OFFSET added to the physics and planner seeds, so the same
students meet new initial states). Design 79: a retrained cap student alone (student_only, no guard, no MPPI fallback) on a robot with actual torque cap D79_CAP,
with the design-66 nuisances (D66_NUISANCE set) or none (empty). Unit i = 0..5 pairs student seed 71 + i with physics seed
8600 + i and planner seeds 8600 + 10 i .. + 5 (6 starts per speed, speeds 0.3 and 0.6, 20 s, as designs 46-67), so every arm sees
the same initial states per unit. Quality statistics from d52_eval.configure (unguarded). d37_eval only accepts actual caps
0.3, 0.4 and 1.0; the choices are dropped for --actual-alpha (its effort-limit assertion still checks 23.7 x cap).
Usage: D79_CAP=0.37 D66_NUISANCE=... d79_eval.py STUDENT_PREFIX UNIT"""
import argparse
import os
import sys

_add = argparse.ArgumentParser.add_argument


def _add_open(self, *a, **k):
    if a and a[0] == "--actual-alpha":
        k.pop("choices", None)
    return _add(self, *a, **k)


argparse.ArgumentParser.add_argument = _add_open

import d37_eval  # noqa: E402
import d52_eval  # noqa: E402
import d66_nuisance  # noqa: E402

CAP = float(os.environ["D79_CAP"])
NUISANCE = d66_nuisance.parse(os.environ.get("D66_NUISANCE", ""))
OFFSET = int(os.environ["D81P_OFFSET"])


def main():
    prefix, unit = sys.argv[1], int(sys.argv[2])
    assert 0 <= unit <= 5 and 0.2 <= CAP <= 1.0
    name = f"{prefix}_{71 + unit}"
    inner = d52_eval.configure(prefix, unit, False, name, None)

    def configure(batch, cfg):
        assert abs(float(cfg["sim"]["motor_strength"]) - CAP) < 1e-9
        if NUISANCE:
            cfg["sim"].update(NUISANCE)
        print(f"D79 evaluation: student {name}, actual cap {CAP}, nuisance {NUISANCE or 'none'}, seed offset {OFFSET}", flush=True)
        done = inner(batch, cfg)

        def finish(sim):
            out = done(sim)
            out["nuisance"] = dict(NUISANCE)
            out["actual_cap"] = CAP
            return out
        return finish

    sys.argv = [sys.argv[0], "baseline", "planner_eval", "--actual-alpha", str(CAP), "--vary-start", "--starts", "6",
                "--physics-seed", str(8600 + OFFSET + unit), "--seed-start", str(8600 + OFFSET + 10 * unit),
                "--policy-mode", "student_only", "--student-name", name]
    d37_eval.main(configure)


if __name__ == "__main__":
    main()
