"""Design 92: a retrained cap teacher (PPO policy, policy.use_as=act, no planner, no student) under the design-79 evaluation: actual cap
D79_CAP, design-66 nuisances (D66_NUISANCE) or none, unit i = 0..5 with physics seed 8600 + i and planner seeds 8600 + 10 i .. + 5
(same initial states as every student test). The teacher run and iteration come from D57_RUN and D57_ITER (rl folder mounted at
SIMDIST_RL_DIR, as design 57). Usage: d92_teacher_eval.py NAME UNIT"""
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


def main():
    name, unit = sys.argv[1], int(sys.argv[2])
    assert 0 <= unit <= 5 and 0.2 <= CAP <= 1.0
    inner = d52_eval.configure(name, unit, False, None, None)

    def configure(batch, cfg):
        assert abs(float(cfg["sim"]["motor_strength"]) - CAP) < 1e-9
        if NUISANCE:
            cfg["sim"].update(NUISANCE)
        cfg["policy"].update(rl_run=os.environ["D57_RUN"], iteration=int(os.environ["D57_ITER"]), use_as="act")
        assert not cfg["control"].get("prior_only") and not (cfg.get("prior") or {}).get("student")
        print(f"D92 evaluation: teacher {name} {os.environ['D57_RUN']} it {os.environ['D57_ITER']}, cap {CAP}, nuisance {NUISANCE or 'none'}", flush=True)
        done = inner(batch, cfg)

        def finish(sim):
            out = done(sim)
            out["nuisance"], out["actual_cap"] = dict(NUISANCE), CAP
            out["teacher"] = dict(rl_run=os.environ["D57_RUN"], iteration=int(os.environ["D57_ITER"]),
                                  acting=sim.rl_policy is not None and sim.expert_use == "act")
            assert out["teacher"]["acting"]
            return out
        return finish

    sys.argv = [sys.argv[0], "baseline", "planner_eval", "--actual-alpha", str(CAP), "--vary-start", "--starts", "6",
                "--physics-seed", str(8600 + unit), "--seed-start", str(8600 + 10 * unit)]
    d37_eval.main(configure)


if __name__ == "__main__":
    main()
