"""Design 106: one Go1 identification log walked by an RL teacher (policy.rl_run, policy.use_as=act; no planner, no student) instead
of the student ensemble of d100_collect_log.py. The collector, its records and its validation are d36_collect.py unchanged, with the
leg fault of D53_LEG (d53_legpatch) and the nuisances of D66_NUISANCE as d100_collect_log.py. The teacher folder is mounted at
SIMDIST_RL_DIR; D106_RUN = its run name, D106_ITER = the policy iteration. The teacher sees its privileged observations (joint
stiffness included), as in designs 57 and 92. Any --speed is allowed."""
import argparse
import os
import sys
from pathlib import Path

_add = argparse.ArgumentParser.add_argument


def _add_open(self, *a, **k):
    if a and a[0] == "--speed":
        k.pop("choices", None)
    return _add(self, *a, **k)


argparse.ArgumentParser.add_argument = _add_open

from simdist.utils import paths  # noqa: E402

import d53_legpatch  # noqa: E402
import d66_nuisance  # noqa: E402

RUN, ITER = os.environ["D106_RUN"], int(os.environ["D106_ITER"])


def patch_compose():
    import hydra
    compose = hydra.compose

    def with_teacher(*a, **k):
        k["overrides"] = list(k.get("overrides") or []) + [f"policy.rl_run={RUN}", f"policy.iteration={ITER}", "policy.use_as=act"]
        print(f"D106 controller: teacher {RUN} iteration {ITER} acting, planner and student off", flush=True)
        return compose(*a, **k)

    hydra.compose = with_teacher


def patch_check():
    import simulate_batch
    original = simulate_batch.BatchSim.__init__

    def init(self, *a, **k):
        original(self, *a, **k)
        assert self.rl_policy is not None and self.expert_use == "act", (self.rl_policy, self.expert_use)  # step(): the teacher acts first
        print("D106 teacher acting check passed", flush=True)

    simulate_batch.BatchSim.__init__ = init


def main():
    argv = list(sys.argv)
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [argv[0], "--headless"]
    import simulate_batch  # noqa: F401  (starts the Isaac app)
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
    patch_compose()
    patch_check()
    sys.argv = argv
    import d36_collect
    d36_collect.run(d36_collect.parse_args())


if __name__ == "__main__":
    main()
