"""Design 84 (seed ensemble): copy of d81p_eval.py whose student is the action average of several retrained students.
D84_MEMBERS = comma-separated student prefixes; for unit i every member contributes its student seed 71 + i, and the raw action
sequences (N, T, A) of the members are averaged (each member keeps its own input scaler). STUDENT_PREFIX names the ensemble only
(output folder and log). D81P_OFFSET as in d81p_eval.py. Design 79: a retrained cap student alone (student_only, no guard, no MPPI fallback) on a robot with actual torque cap D79_CAP,
with the design-66 nuisances (D66_NUISANCE set) or none (empty). Unit i = 0..5 pairs student seed 71 + i with physics seed
8600 + i and planner seeds 8600 + 10 i .. + 5 (6 starts per speed, speeds 0.3 and 0.6, 20 s, as designs 46-67), so every arm sees
the same initial states per unit. Quality statistics from d52_eval.configure (unguarded). d37_eval only accepts actual caps
0.3, 0.4 and 1.0; the choices are dropped for --actual-alpha (its effort-limit assertion still checks 23.7 x cap).
Design 134: D53_LEG (from D134_LEG in d84e_ev_job.sh, default empty) adds a K_p fault through d53_legpatch (e.g. ALL:0.35); a
fractional D66_NUISANCE delay is applied through d66_nuisance.patch_conditions.
Design 140: D129_RESTAND=1 (default empty = off) installs d129_restand (every reset after the first writes the first reset's joint
state with zero joint velocity), as in the design-129 logs.
Usage: D79_CAP=0.37 D66_NUISANCE=... d79_eval.py STUDENT_PREFIX UNIT"""
import argparse
import os
import sys

_add = argparse.ArgumentParser.add_argument


def _add_open(self, *a, **k):
    if a and a[0] == "--actual-alpha":
        k.pop("choices", None)
    return _add(self, *a, **k)


argparse.ArgumentParser.add_argument = _add_open

import d37_eval  # noqa: E402
import d52_eval  # noqa: E402
import d66_nuisance  # noqa: E402

CAP = float(os.environ["D79_CAP"])
NUISANCE = d66_nuisance.parse(os.environ.get("D66_NUISANCE", ""))
OFFSET = int(os.environ["D81P_OFFSET"])
MEMBERS = [m for m in os.environ["D84_MEMBERS"].split(",") if m]
LEG = os.environ.get("D53_LEG", "")  # design 134 (empty = no K_p fault)


def patch_student(unit):
    """Replace simdist's StudentPrior by the members' action average (simulate_batch imports it lazily, after this)."""
    import jax.numpy as jnp
    from simdist.control import student_prior as sp
    base = sp.StudentPrior

    class Ensemble:
        def __init__(self, name):
            self.members = [base(f"{m}_{71 + unit}") for m in MEMBERS]
            m0 = self.members[0]
            assert all((m.H, m.T, m.A) == (m0.H, m0.T, m0.A) for m in self.members)
            self.H, self.T, self.A, self.cfg, self.scaler = m0.H, m0.T, m0.A, m0.cfg, m0.scaler
            print(f"D84 ensemble of {len(self.members)}: {', '.join(f'{m}_{71 + unit}' for m in MEMBERS)}", flush=True)

        def __call__(self, x):
            return jnp.mean(jnp.stack([m(x) for m in self.members]), axis=0)

    sp.StudentPrior = Ensemble


def main():
    prefix, unit = sys.argv[1], int(sys.argv[2])
    assert 0 <= unit <= 5 and 0.2 <= CAP <= 1.0
    name = f"{MEMBERS[0]}_{71 + unit}"  # simdist checks the folder exists; the ensemble replaces the student
    assert len(MEMBERS) >= 2
    patch_student(unit)
    inner = d52_eval.configure(prefix, unit, False, name, None)

    def configure(batch, cfg):
        assert abs(float(cfg["sim"]["motor_strength"]) - CAP) < 1e-9
        if NUISANCE:
            cfg["sim"].update(NUISANCE)
            if NUISANCE.get("act_delay_frac"):  # design 134: fractional delay
                d66_nuisance.patch_conditions()
        if LEG:  # design 134: K_p fault (e.g. ALL:0.35) on top of the cap
            import d53_legpatch
            assert d53_legpatch.install()
            print(f"D134 evaluation K_p fault {LEG}", flush=True)
        if os.environ.get("D129_RESTAND", "") == "1":  # design 140
            import d129_restand
            assert d129_restand.install(batch)
            print("D129 re-stand installed: every reset after the first writes the first reset's joint state", flush=True)
        print(f"D84 evaluation: ensemble {prefix} ({','.join(MEMBERS)}), actual cap {CAP}, nuisance {NUISANCE or 'none'}, seed offset {OFFSET}", flush=True)
        done = inner(batch, cfg)

        def finish(sim):
            out = done(sim)
            out["nuisance"] = dict(NUISANCE)
            out["actual_cap"] = CAP
            if LEG:
                out["leg_fault"] = LEG
            if os.environ.get("D129_RESTAND", "") == "1":
                out["restand"] = True
            out["ensemble"] = dict(name=prefix, members=[f"{m}_{71 + unit}" for m in MEMBERS])
            return out
        return finish

    sys.argv = [sys.argv[0], "baseline", "planner_eval", "--actual-alpha", str(CAP), "--vary-start", "--starts", "6",
                "--physics-seed", str(8600 + OFFSET + unit), "--seed-start", str(8600 + OFFSET + 10 * unit),
                "--policy-mode", "student_only", "--student-name", name]
    d37_eval.main(configure)


if __name__ == "__main__":
    main()
