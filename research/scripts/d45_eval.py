"""Design 45: evaluate the domain-randomized student (and its PPO teacher) on the design-44 trials."""
import sys

import d37_eval
import d44_eval

d44_eval.STUDENT_ARMS.update({"dr_student": "dr", "dr_student_repaired": "dr"})

if __name__ == "__main__":
    if sys.argv[1:3] == ["eval", "dr_teacher"]:
        log = int(sys.argv[3])
        assert log in d44_eval.SEED
        sys.argv = [sys.argv[0], "estimated", "expert_eval", "--actual-alpha", "0.4", "--vary-start",
                    "--physics-seed", str(6700 + log), "--seed-start", str(6700 + 10 * log)]
        d37_eval.main(d44_eval.configure("dr_teacher", log))
    else:
        d44_eval.main()
