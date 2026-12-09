"""Design 55: IRG-v7c (design-54 IRG-v7 with the calibrated leg-severity estimate and d55_ndr students) on logs 36-41, its
fault-free diagnostic, and the true-fault student diagnostic (d53_orc, FL K_p = 0, unguarded)."""
import d54_eval as base

ARMS = ("irg7c", "irg7c_repaired", "oracle_student")
_plan = base.plan


def plan(arm, log):
    if arm == "oracle_student":
        return False, f"d53_orc_{base.SEED[log]}", None, None
    guarded, name, gains, controller = _plan("irg7", log)
    assert name is None or name.startswith("d54_ndr_")
    return guarded, None if name is None else name.replace("d54_ndr_", "d55_ndr_"), gains, controller


base.ARMS = ARMS
base.plan = plan

if __name__ == "__main__":
    base.main()
