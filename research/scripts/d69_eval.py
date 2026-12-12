"""Design 69: design 68 with the clipped two-hypothesis CUSUM (d69_cusum.py). Arms d69_irg (true fault) and
d69_irg_repaired (fault-free); D66_NUISANCE set or empty. Records /own (design 67) and /own_free (design 68)."""
import sys

import d68_cusum  # noqa: F401
import d69_cusum  # noqa: F401
import d67_eval

if __name__ == "__main__":
    arm, log = sys.argv[1], sys.argv[2]
    sys.argv = [sys.argv[0], {"d69_irg": "d67_irg", "d69_irg_repaired": "d67_irg_repaired"}[arm], log]
    d67_eval.main()
