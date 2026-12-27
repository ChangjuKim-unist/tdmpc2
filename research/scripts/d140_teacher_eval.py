"""Design 140: an RL teacher acting alone (policy.use_as=act; no planner, no student) under the design-84 evaluation, as d92_teacher_eval.py
with the design-84/134 options: actual cap D79_CAP, nuisances D66_NUISANCE (a fractional delay through d66_nuisance.patch_conditions),
seed offset D81P_OFFSET (unit i: physics seed 8600 + OFFSET + i, planner seeds 8600 + OFFSET + 10 i .. + 5, the same initial states
as every student test of the unit), a K_p fault D53_LEG through d53_legpatch (e.g. FR:0), and D129_RESTAND=1 = the design-129
re-stand harness. The teacher run and iteration come from D57_RUN and D57_ITER (rl folder mounted at SIMDIST_RL_DIR); the teacher
sees its privileged observations (joint stiffness included), as in designs 57, 92 and 106.
Usage: d140_teacher_eval.py NAME UNIT"""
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
LEG = os.environ.get("D53_LEG", "")
RESTAND = os.environ.get("D129_RESTAND", "") == "1"


def main():
    name, unit = sys.argv[1], int(sys.argv[2])
    assert 0 <= unit <= 5 and 0.2 <= CAP <= 1.0
    inner = d52_eval.configure(name, unit, False, None, None)

    def configure(batch, cfg):
        assert abs(float(cfg["sim"]["motor_strength"]) - CAP) < 1e-9
        if NUISANCE:
            cfg["sim"].update(NUISANCE)
            if NUISANCE.get("act_delay_frac"):
                d66_nuisance.patch_conditions()
        if LEG:
            import d53_legpatch
            assert d53_legpatch.install()
            print(f"D140 evaluation K_p fault {LEG}", flush=True)
        if RESTAND:
            import d129_restand
            assert d129_restand.install(batch)
            print("D129 re-stand installed: every reset after the first writes the first reset's joint state", flush=True)
        cfg["policy"].update(rl_run=os.environ["D57_RUN"], iteration=int(os.environ["D57_ITER"]), use_as="act")
        assert not cfg["control"].get("prior_only") and not (cfg.get("prior") or {}).get("student")
        print(f"D140 evaluation: teacher {name} {os.environ['D57_RUN']} it {os.environ['D57_ITER']}, cap {CAP}, nuisance {NUISANCE or 'none'}, "
              f"seed offset {OFFSET}", flush=True)
        done = inner(batch, cfg)

        def finish(sim):
            out = done(sim)
            out["nuisance"], out["actual_cap"] = dict(NUISANCE), CAP
            if LEG:
                out["leg_fault"] = LEG
            if RESTAND:
                out["restand"] = True
            out["teacher"] = dict(rl_run=os.environ["D57_RUN"], iteration=int(os.environ["D57_ITER"]),
                                  acting=sim.rl_policy is not None and sim.expert_use == "act")
            assert out["teacher"]["acting"]
            return out
        return finish

    sys.argv = [sys.argv[0], "baseline", "planner_eval", "--actual-alpha", str(CAP), "--vary-start", "--starts", "6",
                "--physics-seed", str(8600 + OFFSET + unit), "--seed-start", str(8600 + OFFSET + 10 * unit)]
    d37_eval.main(configure)


if __name__ == "__main__":
    main()
