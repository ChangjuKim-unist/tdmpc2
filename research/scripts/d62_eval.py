"""Design 62: IRG-v7c and the leg-DR student built from teachers trained with the evaluation hold (D61_TASK, D62_HOLD) with the design-58 distillation, on
design-54 logs 36-41 with fault-free diagnostics, and the three design-62 teachers acting directly (design-57 wrapper)."""
import d54_eval as base

_plan = base.plan  # design-54 plan, kept before d57_eval replaces it
import d57_eval  # noqa: E402

ARMS = ("irg7c", "irg7c_repaired", "dr_student", "dr_student_repaired", "teacher_FL000", "teacher_FL005", "teacher_dr")
_teacher = d57_eval.configure
_plain = d57_eval._configure


def plan(arm, log):
    assert arm in ARMS
    if arm.startswith("teacher_"):
        return False, None, None, None
    if arm.startswith("dr_student"):
        return False, f"d62_dr_{base.SEED[log]}", None, None
    guarded, name, gains, controller = _plan("irg7", log)
    assert name is None or name.startswith("d54_ndr_")
    return guarded, None if name is None else name.replace("d54_ndr_", "d62_ndr_"), gains, controller


def configure(arm, log, guarded, name, gains, controller):
    return (_teacher if arm.startswith("teacher_") else _plain)(arm, log, guarded, name, gains, controller)


base.ARMS = ARMS
base.plan = plan
base.configure = configure

if __name__ == "__main__":
    base.main()
