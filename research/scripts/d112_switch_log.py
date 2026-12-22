"""Design 112: one Go1 log slot walked by the student ensemble (as d100_collect_log.py) that hands the robot to a per-leg RL teacher
(as d106_teacher_log.py) at a fixed control tick, with design 37's start variation at every reset (as d107_vary_log.py).
D112_SWITCH = first log row (control tick, settling included; d36_collect records row k before BatchSim.step runs with total == k)
at which the teacher acts: -1 = never (the student walks the whole slot), 0 = the teacher walks the whole slot. Before the switch the
run is the student log of the same seed and unit tick for tick (deterministic walker; the driver checks it row by row).
The teacher sees its privileged observations as in designs 106 and 107 (the switch is only run for right leg decisions, so the
stiffness it sees is the one it was trained with). D99_MEMBERS and D99_UNIT as d100_collect_log.py; D106_RUN, D106_ITER and
SIMDIST_RL_DIR as d106_teacher_log.py. Usage: d112_switch_log.py collect ARGS...   (d36_collect arguments)"""
import os
import sys
from pathlib import Path

import d100_collect_log as S  # noqa: E402  (also opens --speed, reads D99_MEMBERS / D99_UNIT)
import d36_collect  # noqa: E402
from d37_eval import install_start_variation  # noqa: E402
from simdist.utils import paths  # noqa: E402

import d53_legpatch  # noqa: E402
import d66_nuisance  # noqa: E402

SWITCH = int(os.environ["D112_SWITCH"])
RUN, ITER = os.environ["D106_RUN"], int(os.environ["D106_ITER"])
STUDENT_USE = "d112_student"  # any value other than act / init / student_act keeps the planner path (prior_only = the student)


def patch_compose():
    import hydra
    compose = hydra.compose

    def with_both(*a, **k):
        k["overrides"] = list(k.get("overrides") or []) + [
            "control.prior_only=true", f"prior.student={S.MEMBERS[0]}_{71 + S.UNIT}",
            f"policy.rl_run={RUN}", f"policy.iteration={ITER}", f"policy.use_as={STUDENT_USE}"]
        print(f"D112 controller: student ensemble ({','.join(S.MEMBERS)}, unit {S.UNIT}) until tick {SWITCH}, "
              f"then teacher {RUN} iteration {ITER}", flush=True)
        return compose(*a, **k)

    hydra.compose = with_both


def patch_step():
    import simulate_batch
    B = simulate_batch.BatchSim
    step, init = B.step, B.__init__

    def init_checked(self, *a, **k):
        init(self, *a, **k)
        assert self.rl_policy is not None and self.student is not None and self.expert_use == STUDENT_USE
        self.d112_teacher = False
        print("D112 student and teacher loaded", flush=True)

    def switched(self):
        teacher = SWITCH >= 0 and self.total >= SWITCH
        if teacher and not self.d112_teacher:
            print(f"D112 switch: the teacher acts from tick {self.total}", flush=True)
            self.d112_teacher = True
        self.expert_use = "act" if teacher else STUDENT_USE
        return step(self)

    B.__init__, B.step = init_checked, switched


def main():
    assert len(S.MEMBERS) >= 2 and 0 <= S.UNIT <= 5 and SWITCH >= -1
    argv = list(sys.argv)
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [argv[0], "--headless"]
    import simulate_batch  # noqa: F401  (starts the Isaac app)
    variation = install_start_variation(simulate_batch)
    print(f"D107 start variation installed (seed {argv[argv.index('--seed') + 1]}): {variation}", flush=True)
    assert d53_legpatch.install()
    nuisance = os.environ.get("D66_NUISANCE", "")
    if nuisance:
        assert d66_nuisance.install(simulate_batch)
    import d36_validate
    if nuisance:  # as d66_collect_log.py
        import d66_validate
        os.environ["D66_DELAY"] = str(d66_nuisance.parse(nuisance).get("act_delay_steps", 0))
        d36_validate.validate = d66_validate.validate
    else:  # as d54_collect_log.py
        import d54_validate
        d36_validate.validate = d54_validate.validate
    S.patch_student()
    patch_compose()
    patch_step()
    sys.argv = argv
    d36_collect.run(d36_collect.parse_args())


if __name__ == "__main__":
    main()
