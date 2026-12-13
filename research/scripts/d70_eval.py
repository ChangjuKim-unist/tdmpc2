"""Design 70: cap-fault evaluation with the joint-residual CUSUM guard (d70_cusum.py) in place of the design-69 clipped
world-model-loss CUSUM. Arms d70_irg (true fault) and d70_irg_repaired (fault-free); D66_NUISANCE set or empty; D70_LOG
selects the leave-one-log-out joint model. Records /own (design 67) and /own_free (design 68)."""
import sys

import d68_cusum  # noqa: F401
import d69_cusum  # noqa: F401
import d70_cusum
import d67_eval

if __name__ == "__main__":
    arm, log = sys.argv[1], sys.argv[2]
    assert d70_cusum.os.environ["D70_LOG"] == log, "D70_LOG must equal the log"
    d70_cusum.install()
    sys.argv = [sys.argv[0], {"d70_irg": "d67_irg", "d70_irg_repaired": "d67_irg_repaired"}[arm], log]
    d67_eval.main()
