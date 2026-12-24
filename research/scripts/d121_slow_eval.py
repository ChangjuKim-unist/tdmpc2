"""Design 121, check of rule 2 before registering its design (slow-command fallback; not registered): d84e_eval.py (seed-ensemble student alone at actual cap D79_CAP, design-66 nuisances or none)
whose student sees its forward-velocity command scaled: every call multiplies fut_cmds[..., 0] (v_x, all T+1 future steps) of the
student's input by D122_VX_SCALE (0 < scale <= 1). Lateral and yaw commands, the environment's command, the reward and the
return are unchanged, so the return still measures tracking of the test command (0.3 / 0.6 m/s). Everything else as d84e_eval.py.
Usage: D122_VX_SCALE=0.5 D79_CAP=0.30 D66_NUISANCE=... D81P_OFFSET=... D84_MEMBERS=... d121_slow_eval.py NAME UNIT"""
import os

import numpy as np

import d84e_eval as E

SCALE = float(os.environ["D122_VX_SCALE"])
assert 0.0 < SCALE <= 1.0, SCALE
_patch = E.patch_student


def patch_student(unit):
    _patch(unit)
    from simdist.control import student_prior as sp
    ensemble = sp.StudentPrior

    class Slow(ensemble):
        calls = 0

        def __call__(self, x):
            c = np.array(x["fut_cmds"], dtype=np.float32, copy=True)
            if Slow.calls == 0:
                print(f"D122 first call: fut_cmds shape {c.shape}, v_x before {float(np.abs(c[..., 0]).max()):.3f}", flush=True)
            c[..., 0] *= SCALE
            Slow.calls += 1
            return super().__call__(dict(x, fut_cmds=c))

    sp.StudentPrior = Slow
    print(f"D122 student forward command x {SCALE} (student input only; environment command and reward unchanged)", flush=True)


E.patch_student = patch_student

if __name__ == "__main__":
    E.main()
