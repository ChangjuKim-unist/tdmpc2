"""Design 59: IRG-v7c and the leg-DR student with the design-58 distillation (DAgger 6 rounds, labels x4, fit 3000) on the
design-56 teachers, on design-54 logs 36-41, with fault-free diagnostics. Same protocol as d56_eval; only student names change."""
import d54_eval as base

ARMS = ("irg7c", "irg7c_repaired", "dr_student", "dr_student_repaired")
_plan = base.plan


def plan(arm, log):
    if arm.startswith("dr_student"):
        return False, f"d59_dr_{base.SEED[log]}", None, None
    guarded, name, gains, controller = _plan("irg7", log)
    assert name is None or name.startswith("d54_ndr_")
    return guarded, None if name is None else name.replace("d54_ndr_", "d59_ndr_"), gains, controller


base.ARMS = ARMS
base.plan = plan

if __name__ == "__main__":
    base.main()
