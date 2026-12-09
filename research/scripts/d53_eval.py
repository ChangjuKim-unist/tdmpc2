"""Design 53 stage A: eligibility and headroom of the one-leg fault (FL, K_p = 0, K_d fixed) on Go1 logs 30-35.
Arms: the unadapted MPPI (go1_paper), the student trained at the true fault, the student trained with leg DR."""
import argparse
import os
import sys
from pathlib import Path

from simdist.utils import paths

import d37_eval
import d49_eval
import d53_legpatch

LOGS = (30, 31, 32, 33, 34, 35)
SEED = {log: 71 + i for i, log in enumerate(LOGS)}
ARMS = ("mppi", "oracle_student", "dr_student")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("log_id", type=int, choices=LOGS)
    args = parser.parse_args()
    assert os.environ.get("D53_LEG") == "FL:0"
    argv = ["baseline", "planner_eval", "--actual-alpha", "1.0", "--vary-start", "--starts", "6",
            "--physics-seed", str(6800 + args.log_id), "--seed-start", str(6800 + 10 * args.log_id)]
    if args.arm != "mppi":
        name = {"oracle_student": "d53_orc", "dr_student": "d53_dr"}[args.arm]
        argv += ["--policy-mode", "student_only", "--student-name", f"{name}_{SEED[args.log_id]}"]
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [sys.argv[0], "--headless"]
    import simulate_batch  # noqa: F401  (starts the Isaac app before the patch)
    d53_legpatch.install()
    sys.argv = [sys.argv[0]] + argv
    configure = d49_eval.configure(args.arm, args.log_id, False, None, None)
    d37_eval.main(configure)


if __name__ == "__main__":
    main()
