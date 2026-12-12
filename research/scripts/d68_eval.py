"""Design 68: the design-67 systems (cap: IRG-v7 with student d67_ndr_SEED; leg: IRG-v7c with student d62_ndr) with the
two-hypothesis CUSUM recovery detection (d68_cusum.py) in place of the window-sum kappa. Fault records /own (design 67,
nuisance DR, identified fault), fault-free records /own_free (design 68, nuisance DR, no fault). Arms d68_irg (true fault)
and d68_irg_repaired (fault-free); D66_NUISANCE set or empty as in design 67. Everything else is unchanged."""
import sys

import d68_cusum  # noqa: F401  (patches the guards before d52_eval / d65_eval are imported)
import d67_eval

if __name__ == "__main__":
    arm, log = sys.argv[1], sys.argv[2]
    sys.argv = [sys.argv[0], {"d68_irg": "d67_irg", "d68_irg_repaired": "d67_irg_repaired"}[arm], log]
    d67_eval.main()
