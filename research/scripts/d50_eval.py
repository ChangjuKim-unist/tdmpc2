"""Design 50: the design-44 T1 comparators (FT, consensus fallback, nominal student, nominal MPPI) at actual cap 30% on
logs 24-29, same starts and planner seeds as design 49; plus an IRG-v5 rerun on one log (determinism check)."""
import argparse
import sys

import d37_eval
import d44_eval
import d49_eval

LOGS = d49_eval.LOGS
ARMS = ("ft", "fallback", "nominal_student", "nominal_mppi", "irg5_rerun")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("log_id", type=int, choices=LOGS)
    args = parser.parse_args()
    argv = ["nominal" if args.arm == "nominal_mppi" else "baseline", "planner_eval", "--actual-alpha", "0.3", "--vary-start",
            "--starts", "6", "--physics-seed", str(6800 + args.log_id), "--seed-start", str(6800 + 10 * args.log_id)]
    if args.arm == "irg5_rerun":
        guarded, name, alpha_guard = d49_eval.plan("irg5", args.log_id)
        configure = d49_eval.configure("irg5", args.log_id, guarded, name, alpha_guard)
        if not guarded:
            argv += ["--policy-mode", "student_only", "--student-name", name]
    else:
        configure = d44_eval.configure(args.arm, args.log_id)
        if args.arm == "nominal_student":  # design-43 nominal students exist for seeds 71-73 only (as est30 in design 49)
            argv += ["--policy-mode", "student_only", "--student-name", f"d43_nom_{71 + LOGS.index(args.log_id) % 3}"]
    sys.argv = [sys.argv[0]] + argv
    d37_eval.main(configure)


if __name__ == "__main__":
    main()
