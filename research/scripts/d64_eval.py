"""Design 64: IRG-v7c on the uniform gain loss (every joint K_p scaled by D64_TRUE, e.g. 0.35) on Go1 logs D64_LOGS, with
the drmix DR student, FT, consensus fallback, nominal student and nominal MPPI, and fault-free diagnostics. Wraps d54_eval
(plan follows the identification result; students d64_ndr_SEED and d64_dr_SEED; the true fault is ALL:D64_TRUE)."""
import os
import sys
from pathlib import Path

import d53_legpatch
import d54_eval as base
import d37_eval
from simdist.utils import paths

LOGS = tuple(int(x) for x in os.environ["D64_LOGS"].split(","))
TRUE = float(os.environ["D64_TRUE"])
assert len(LOGS) == 6 and 0.0 < TRUE < 1.0
base.LOGS = LOGS
base.SEED = {log: 71 + i for i, log in enumerate(LOGS)}
_plan = base.plan


def plan(arm, log):
    if arm.startswith("dr_student"):
        return False, f"d64_dr_{base.SEED[log]}", None, None
    if arm == "nominal_student":
        return False, f"d43_nom_{71 + LOGS.index(log) % 3}", None, None
    guarded, name, gains, controller = _plan("irg7" if arm.startswith("irg7") else arm, log)
    assert name is None or name.startswith("d54_ndr_")
    return guarded, None if name is None else name.replace("d54_ndr_", "d64_ndr_"), gains, controller


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=base.ARMS)
    parser.add_argument("log_id", type=int, choices=LOGS)
    args = parser.parse_args()
    repaired = args.arm.endswith("_repaired")
    if repaired:
        os.environ.pop("D53_LEG", None)
    else:
        os.environ["D53_LEG"] = f"ALL:{TRUE}"
    guarded, name, gains, controller = plan(args.arm, args.log_id)
    argv = ["nominal" if args.arm == "nominal_mppi" else "baseline", "planner_eval", "--actual-alpha", "1.0", "--vary-start",
            "--starts", "6", "--physics-seed", str(6800 + args.log_id), "--seed-start", str(6800 + 10 * args.log_id)]
    if not guarded and name is not None:
        argv += ["--policy-mode", "student_only", "--student-name", name]
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [sys.argv[0], "--headless"]
    import simulate_batch  # noqa: F401  (starts the Isaac app before the fault patch)
    assert bool(d53_legpatch.install()) != repaired
    sys.argv = [sys.argv[0]] + argv
    d37_eval.main(base.configure(args.arm, args.log_id, guarded, name, gains, controller))


base.plan = plan

if __name__ == "__main__":
    main()
