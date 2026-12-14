"""Design 72: leg-fault evaluation with the joint-residual CUSUM guard (d72_cusum.py) in place of the design-69 clipped
world-model-loss CUSUM. Arms d72_irg (true fault, FL K_p 0) and d72_irg_repaired (fault-free); D66_NUISANCE set or empty.
Records /own (design 67) and /own_free (design 68). Everything else as design 69 (d67_eval -> d65_eval, D67_FAULT=leg)."""
import os
import sys

import d68_cusum  # noqa: F401
import d69_cusum  # noqa: F401
import d72_cusum
import d67_eval

if __name__ == "__main__":
    assert os.environ["D67_FAULT"] == "leg"
    arm, log = sys.argv[1], sys.argv[2]
    d72_cusum.install()
    sys.argv = [sys.argv[0], {"d72_irg": "d67_irg", "d72_irg_repaired": "d67_irg_repaired"}[arm], log]
    d67_eval.main()
