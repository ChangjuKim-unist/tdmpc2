"""Design 60: the design-56 IRG-v7c teachers (FL U(0, 0.10) and FL U(0, 0.05), PPO 1000 iterations) act directly, and the
design-59 FL U(0, 0.10) students (d59_ndr_71 on logs 36-38, d59_ndr_74 on logs 39-41) act alone, under the design-54 protocol
on logs 36-41 with the FL K_p = 0 fault. Teacher arms reuse the design-57 wrapper (D57_RUN, D57_ITER)."""
import d54_eval as base
import d57_eval

ARMS = ("teacher_FL005", "teacher_FL000", "student_FL005")
_teacher = d57_eval.configure
_plain = d57_eval._configure


def plan(arm, log):
    assert arm in ARMS
    if arm == "student_FL005":
        return False, f"d59_ndr_{71 if log <= 38 else 74}", None, None
    return False, None, None, None


def configure(arm, log, guarded, name, gains, controller):
    return (_plain if arm.startswith("student") else _teacher)(arm, log, guarded, name, gains, controller)


base.ARMS = ARMS
base.plan = plan
base.configure = configure

if __name__ == "__main__":
    base.main()
