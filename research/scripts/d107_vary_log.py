"""Design 107: the identification log collectors with design 37's start variation (d37_eval.install_start_variation: root roll and
pitch U(-0.04, 0.04), yaw U(-0.08, 0.08), velocity x and y U(-0.06, 0.06) m/s at every reset, drawn from the env RNG that the
collector seeds with the log seed). Without it the Go1 simulation env has no reset randomization and no observation noise, so a
deterministic walker (an RL teacher, or a student ensemble unit) gives the same log for every seed (design 106, unregistered: same
trajectories to the bit). Kinds: student = d100_collect_log.py (D99_MEMBERS, D99_UNIT), teacher = d106_teacher_log.py (D106_RUN,
D106_ITER). Usage: d107_vary_log.py student|teacher collect ARGS...
Design 129: D129_RESTAND=1 (default empty = off) also installs d129_restand (every reset after the first writes the first reset's
joint state with zero joint velocity)."""
import os
import sys

import d36_collect
from d37_eval import install_start_variation


def main():
    kind = sys.argv.pop(1)
    assert kind in ("student", "teacher"), kind
    original = d36_collect.run

    def run(args):
        import simulate_batch
        variation = install_start_variation(simulate_batch)
        print(f"D107 start variation installed (seed {args.seed}): {variation}", flush=True)
        if os.environ.get("D129_RESTAND", "") == "1":
            import d129_restand
            assert d129_restand.install(simulate_batch)
            print("D129 re-stand installed: every reset after the first writes the first reset's joint state", flush=True)
        return original(args)

    d36_collect.run = run
    if kind == "student":
        import d100_collect_log as collector
    else:
        import d106_teacher_log as collector
    collector.main()


if __name__ == "__main__":
    main()
