"""Design 56: IRG-v7c, leg-DR and true-fault students retrained with a PPO budget of 1000 iterations (D53_ITERS), on design-54
logs 36-41, with fault-free diagnostics. Same protocol as d54_eval/d55_eval; only the student names change."""
import d54_eval as base

ARMS = ("irg7c", "irg7c_repaired", "dr_student", "dr_student_repaired", "oracle_student")
_plan = base.plan


def plan(arm, log):
    if arm == "oracle_student":
        return False, f"d56_orc_{base.SEED[log]}", None, None
    if arm.startswith("dr_student"):
        return False, f"d56_dr_{base.SEED[log]}", None, None
    guarded, name, gains, controller = _plan("irg7", log)
    assert name is None or name.startswith("d54_ndr_")
    return guarded, None if name is None else name.replace("d54_ndr_", "d56_ndr_"), gains, controller


base.ARMS = ARMS
base.plan = plan

if __name__ == "__main__":
    base.main()
