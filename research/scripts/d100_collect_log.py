"""Design 100: d99_collect_log.py with any --speed (the collector's choices 0.3/0.6 are dropped, as d84e_eval.py drops them for
--actual-alpha), for the fast-command probe. Otherwise identical.
Design 99: one Go1 identification log as d66_collect_log.py (cap from --alpha, nuisances of D66_NUISANCE, empty = none),
but walked by a retrained student ensemble instead of the MPPI planner. The collector, its records and its validation are
d36_collect.py unchanged; only the simulate_batch config gets control.prior_only=true and prior.student=..., as the
evaluation does for --policy-mode student_only (d37_eval.py), and the student is the action average of the members
(d84e_eval.patch_student). D99_MEMBERS = comma-separated student prefixes, D99_UNIT = 0..5 (student seed 71 + unit)."""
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

from simdist.utils import paths

import d53_legpatch
import d66_nuisance

MEMBERS = [m for m in os.environ["D99_MEMBERS"].split(",") if m]
UNIT = int(os.environ["D99_UNIT"])


def patch_student():
    import jax.numpy as jnp
    from simdist.control import student_prior as sp
    base = sp.StudentPrior

    class Ensemble:
        def __init__(self, name):
            self.members = [base(f"{m}_{71 + UNIT}") for m in MEMBERS]
            m0 = self.members[0]
            assert all((m.H, m.T, m.A) == (m0.H, m0.T, m0.A) for m in self.members)
            self.H, self.T, self.A, self.cfg, self.scaler = m0.H, m0.T, m0.A, m0.cfg, m0.scaler
            print(f"D100 ensemble of {len(self.members)}: {', '.join(f'{m}_{71 + UNIT}' for m in MEMBERS)}", flush=True)

        def __call__(self, x):
            return jnp.mean(jnp.stack([m(x) for m in self.members]), axis=0)

    sp.StudentPrior = Ensemble


def patch_compose():
    import hydra
    compose = hydra.compose

    def with_student(*a, **k):
        k["overrides"] = list(k.get("overrides") or []) + ["control.prior_only=true", f"prior.student={MEMBERS[0]}_{71 + UNIT}"]
        print(f"D100 controller: student ensemble ({','.join(MEMBERS)}, unit {UNIT}), planner off", flush=True)
        return compose(*a, **k)

    hydra.compose = with_student


def main():
    assert len(MEMBERS) >= 2 and 0 <= UNIT <= 5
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
    patch_student()
    patch_compose()
    sys.argv = argv
    import d36_collect
    d36_collect.run(d36_collect.parse_args())


if __name__ == "__main__":
    main()
