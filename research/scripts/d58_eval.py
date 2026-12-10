"""Design 58: students after DAgger rounds 1-6 (design-56 true-fault teacher, labels x4, fit 3000 per round) act alone
(student_only) under the design-54 protocol on logs 36-41 with the FL K_p = 0 fault. Only the student names change."""
import d54_eval as base

ARMS = tuple(f"dagger_r{k}" for k in range(1, 7))


def plan(arm, log):
    assert arm in ARMS
    return False, f"d58_orc_r{arm[-1]}_{base.SEED[log]}", None, None


base.ARMS = ARMS
base.plan = plan

if __name__ == "__main__":
    base.main()
