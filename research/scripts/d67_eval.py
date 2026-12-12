"""Design 67: evaluation of the nuisance-DR systems, with or without the design-66 nuisances (D66_NUISANCE set or empty).
D67_FAULT=cap (design-49 root, logs 24-29, actual cap 0.3; repaired = 1.0): d67_irg[_repaired] = design-52 IRG-v7 with the
student d67_ndr_SEED (nuisance-DR retraining at the identified range) and kappa from /own (d67_record.py cap, nuisance DR);
d67_drn = the nuisance-DR broad-DR student d67_drn_SEED (U(0.3, 1.0)) alone. D67_FAULT=leg (design-62 root, logs 36-41,
FL K_p = 0; repaired = no fault): d67_irg[_repaired] = design-65 IRG-v7c (student d62_ndr unchanged) with kappa from the
twelve /own/s0[36]_* records of d67_record.py leg (nuisance DR). Identification, tau and the fault logs are unchanged."""
import os
import sys

import d37_eval
import d66_nuisance

FAULT = os.environ["D67_FAULT"]
assert FAULT in ("cap", "leg")
NUISANCE = d66_nuisance.parse(os.environ.get("D66_NUISANCE", ""))
ARMS = {"cap": ("d67_irg", "d67_irg_repaired", "d67_drn"), "leg": ("d67_irg", "d67_irg_repaired")}[FAULT]
_main = d37_eval.main


def main_with_nuisance(configure):
    def outer(batch, cfg):
        if NUISANCE:
            cfg["sim"].update(NUISANCE)
        print(f"D67 evaluation nuisance: {NUISANCE or 'none'}", flush=True)
        done = configure(batch, cfg)

        def finish(sim):
            out = done(sim)
            out["nuisance"] = dict(NUISANCE, fault=FAULT)
            return out
        return finish
    return _main(outer)


d37_eval.main = main_with_nuisance


def main():
    arm, log = sys.argv[1], int(sys.argv[2])
    assert arm in ARMS, arm
    suffix = "_repaired" if arm.endswith("_repaired") else ""
    if FAULT == "leg":
        os.environ["D65_FAULT"] = "leg"
        import d65_eval
        sys.argv = [sys.argv[0], "d65_irg" + suffix, str(log)]
        d65_eval.main()
        return
    import json
    from pathlib import Path
    import d52_eval
    assert log in d52_eval.LOGS

    def plan(_arm, log):
        ident = {r["name"]: r for r in json.loads(Path("/study/calibration.json").read_text())["test"]}[f"test_{log}"]
        if not ident["accepted"]:
            return True, None, None
        return True, f"d67_ndr_{d52_eval.SEED[log]}", float(ident["retrain_cap"])
    d52_eval.plan = plan
    if arm == "d67_drn":
        name = f"d67_drn_{d52_eval.SEED[log]}"
        sys.argv = [sys.argv[0], "baseline", "planner_eval", "--actual-alpha", "0.3", "--vary-start", "--starts", "6",
                    "--physics-seed", str(6800 + log), "--seed-start", str(6800 + 10 * log),
                    "--policy-mode", "student_only", "--student-name", name]
        d37_eval.main(d52_eval.configure("dr_student", log, False, name, None))
        return
    sys.argv = [sys.argv[0], "irg7" + suffix, str(log)]
    d52_eval.main()


if __name__ == "__main__":
    main()
