"""Design 112: one Go1 log slot walked by the student ensemble (as d100_collect_log.py) that hands the robot to a per-leg RL teacher
(as d106_teacher_log.py) at a fixed control tick, with design 37's start variation at every reset (as d107_vary_log.py).
D112_SWITCH = first log row (control tick, settling included; d36_collect records row k before BatchSim.step runs with total == k)
at which the teacher acts: -1 = never (the student walks the whole slot), 0 = the teacher walks the whole slot. Before the switch the
run is the student log of the same seed and unit tick for tick (deterministic walker; the driver checks it row by row).
The teacher sees its privileged observations as in designs 106 and 107 (the switch is only run for right leg decisions, so the
stiffness it sees is the one it was trained with). D99_MEMBERS and D99_UNIT as d100_collect_log.py; D106_RUN, D106_ITER and
SIMDIST_RL_DIR as d106_teacher_log.py. Usage: d112_switch_log.py collect ARGS...   (d36_collect arguments)
Design 123: D123_SLOW = target forward speed (m/s) after the switch (empty = unchanged). At the switch tick the forward target position
of the command term is re-anchored at the robot's current forward position (no catch-up of the lag the student built up) and its
speed scale is set to D123_SLOW / slot speed, so the teacher walks at D123_SLOW for the rest of the slot (resets keep the scale).
Design 125: D123_STAND = seconds of standing first (empty = none): the speed scale is 0 (the target position holds) for that long after
the switch, then the target position is re-anchored again and the scale becomes D123_SLOW / slot speed.
D129_PLANNER = 1 (default empty = off): from the switch tick the SimDist planner acts instead of the teacher: the controller plans
(control.prior_only off) with the world model's own policy head as the prior (the student prior is dropped), as the default planner
walk (designs 94-104); the teacher is loaded but never acts. Combines with D123_SLOW / D123_STAND.
Design 129: D129_RESTAND=1 (default empty = off) installs d129_restand (every reset after the first writes the first reset's joint
state with zero joint velocity), as d107_vary_log.py."""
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
SLOW = os.environ.get("D123_SLOW", "")  # design 123
STAND = os.environ.get("D123_STAND", "")  # design 125
PLANNER = os.environ.get("D129_PLANNER", "") == "1"  # planner hand-over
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
            print(f"D112 switch: the {'planner' if PLANNER else 'teacher'} acts from tick {self.total}", flush=True)
            self.d112_teacher = True
            if PLANNER:
                to_planner(self)
            if SLOW:
                slow_down(self)
        if getattr(self, "d125_walk_at", None) is not None and self.total >= self.d125_walk_at:
            self.d125_walk_at = None
            slow_down(self)
        self.expert_use = "act" if teacher and not PLANNER else STUDENT_USE
        return step(self)

    B.__init__, B.step = init_checked, switched


def to_planner(sim):
    """Planner hand-over: plan from now on with the world model's policy head as the prior (the default SimDist planner)."""
    c = sim.controller
    c.ctrl_cfg = dict(c.ctrl_cfg)
    c.ctrl_cfg["prior_only"] = False
    c.external_prior = None
    print(f"D129 planner hand-over at tick {sim.total}: prior_only {c.ctrl_cfg['prior_only']}, prior = policy head", flush=True)


def slow_down(sim):
    """Design 123: slow command after the switch (see the module docstring). Design 125: with D123_STAND the first call stands (scale
    0, target re-anchored) and schedules the second call, which re-anchors again and walks at D123_SLOW."""
    import numpy as np
    import torch
    assert not sim.cmd_ramp_steps, "D123_SLOW needs sim.cmd_ramp_steps off"
    term = sim.cmd_term
    fv = np.array([v for v, _ in sim.pairs], np.float32)
    stand = bool(STAND) and not getattr(sim, "d125_stood", False)
    if stand:
        sim.d125_stood = True
        sim.d125_walk_at = sim.total + max(1, int(round(float(STAND) / float(sim.env.step_dt))))
        scale = np.zeros_like(fv)
    else:
        scale = float(SLOW) / fv
        assert np.all((scale > 0) & (scale <= 1)), scale
    err = term._compute_errors(range(term.num_envs))["x_error"]
    before = err.detach().cpu().numpy().copy()
    term.x_des -= err
    term.speed_scale = torch.from_numpy(scale.astype(np.float32)).to(term.x_des.device)
    if stand:
        print(f"D125 stand after the switch: speed scale 0 from tick {sim.total} to tick {sim.d125_walk_at} ({float(STAND)} s), "
              f"target position re-anchored (x error {np.round(before, 3).tolist()} m -> 0)", flush=True)
    else:
        print(f"D123 slow command after the switch: target {float(SLOW)} m/s, speed scale {np.round(scale, 3).tolist()}, "
              f"target position re-anchored (x error {np.round(before, 3).tolist()} m -> 0) at tick {sim.total}", flush=True)


def main():
    assert len(S.MEMBERS) >= 2 and 0 <= S.UNIT <= 5 and SWITCH >= -1
    assert not STAND or SLOW, "D123_STAND needs D123_SLOW"
    argv = list(sys.argv)
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [argv[0], "--headless"]
    import simulate_batch  # noqa: F401  (starts the Isaac app)
    variation = install_start_variation(simulate_batch)
    print(f"D107 start variation installed (seed {argv[argv.index('--seed') + 1]}): {variation}", flush=True)
    if os.environ.get("D129_RESTAND", "") == "1":
        import d129_restand
        assert d129_restand.install(simulate_batch)
        print("D129 re-stand installed: every reset after the first writes the first reset's joint state", flush=True)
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
