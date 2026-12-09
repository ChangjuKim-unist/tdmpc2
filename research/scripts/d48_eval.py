"""Design 48: the abstract's Go1 form. MPPI plans on a world model distilled from the retrained expert's rollouts
(IRG: narrow DR around the identified cap; DR: U(0.3, 1.0)). Same paired 20-second trials as designs 46-47."""
import argparse
import sys

import d37_eval
import d46_eval

LOGS = (18, 19, 20, 21, 22, 23)
ARMS = ("irg_wm", "dr_wm", "irg_wm_repaired", "dr_wm_repaired")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("log_id", type=int, choices=LOGS)
    args = parser.parse_args()
    cap = "1.0" if args.arm.endswith("_repaired") else "0.4"
    # parent "estimated" plans with d37_final:369920; the job mounts this arm's distilled model under that name.
    sys.argv = [sys.argv[0], "estimated", "planner_eval", "--actual-alpha", cap, "--vary-start", "--starts", "6",
                "--physics-seed", str(6800 + args.log_id), "--seed-start", str(6800 + 10 * args.log_id)]
    d37_eval.main(d46_eval.configure(args.arm, args.log_id, False, None, None))


if __name__ == "__main__":
    main()
