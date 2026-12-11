"""Design 66 part B: the deployed systems under sim-to-real nuisances (D66_NUISANCE: friction, trunk mass, action delay) on
top of the fault. D66_FAULT=cap: actual cap 0.3, logs 24-29, design-52 IRG-v7 (students d49_ndr), FT and consensus fallback
(design 44/50 configuration), DR student d43_dr. D66_FAULT=leg: FL K_p = 0, logs 36-41, design-62 IRG-v7c (d62_ndr), FT,
fallback (design 54) and DR student d62_dr. Identification, students and tau are the original ones (no nuisance); kappa is design 52's for the cap and design 65's
(start-varied six-seed records, own65) for the leg."""
import argparse
import os
import sys
from pathlib import Path

import d37_eval
import d66_nuisance

FAULT = os.environ["D66_FAULT"]
NUISANCE = d66_nuisance.parse(os.environ["D66_NUISANCE"])
assert FAULT in ("cap", "leg") and NUISANCE
ARMS = ("d66_irg", "d66_ft", "d66_fallback", "d66_dr")


def systems(arm, log):
    """Return (student name for student_only or None, configure(batch, cfg))."""
    if FAULT == "cap":
        import d44_eval
        import d52_eval
        if arm == "d66_irg":
            guarded, name, alpha = d52_eval.plan("irg7", log)
            return (None if guarded else name), d52_eval.configure("irg7", log, guarded, name, alpha)
        if arm == "d66_dr":
            name = f"d43_dr_{d52_eval.SEED[log]}"
            return name, d52_eval.configure("dr_student", log, False, name, None)
        return None, d44_eval.configure(arm[4:], log)
    import d62_eval  # patches d54_eval
    if arm == "d66_irg":
        planned = d62_eval.plan("irg7c", log)
    elif arm == "d66_dr":
        planned = d62_eval.plan("dr_student", log)
    else:
        planned = d62_eval._plan(arm[4:], log)  # design-54 plan: (False, None, None, "ft" | "fallback")
    guarded, name = planned[0], planned[1]
    return (name if not guarded and name is not None else None), d62_eval.configure("irg7c" if arm == "d66_irg" else arm[4:], log, *planned)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("log_id", type=int)
    a = p.parse_args()
    logs = (24, 25, 26, 27, 28, 29) if FAULT == "cap" else (36, 37, 38, 39, 40, 41)
    assert a.log_id in logs
    if FAULT == "leg":
        os.environ["D53_LEG"] = "FL:0"
        from simdist.utils import paths
        sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
        sys.argv = [sys.argv[0], "--headless"]
        import simulate_batch  # noqa: F401  (starts the Isaac app before the leg patch)
        import d53_legpatch
        assert d53_legpatch.install()
        os.environ["D65_FAULT"] = "leg"
        import d65_eval  # noqa: F401  (kappa from the /own/s0[36]_* records)
    student, inner0 = systems(a.arm, a.log_id)

    def configure(batch, cfg):
        cfg["sim"].update(NUISANCE)
        print(f"D66 nuisance: {NUISANCE}", flush=True)
        done = inner0(batch, cfg)

        def finish(sim):
            out = done(sim)
            out["nuisance"] = dict(NUISANCE, fault=FAULT)
            return out
        return finish

    argv = ["baseline", "planner_eval", "--actual-alpha", "0.3" if FAULT == "cap" else "1.0", "--vary-start", "--starts", "6",
            "--physics-seed", str(6800 + a.log_id), "--seed-start", str(6800 + 10 * a.log_id)]
    if student is not None:
        argv += ["--policy-mode", "student_only", "--student-name", student]
    sys.argv = [sys.argv[0]] + argv
    d37_eval.main(configure)


if __name__ == "__main__":
    main()
