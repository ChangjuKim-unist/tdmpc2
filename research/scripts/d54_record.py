"""Design 54: the student's own record (d52_record.py, unchanged) in the simulator with the identified one-leg fault
(D53_LEG set by the job to the estimate, fixed leg and K_p scale), cap 1.0."""
import os
import sys
from pathlib import Path

from simdist.utils import paths

import d53_legpatch


def main():
    argv = list(sys.argv)
    assert os.environ.get("D53_LEG") and not os.environ["D53_LEG"].startswith("dr")
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [argv[0], "--headless"]
    import simulate_batch  # noqa: F401
    assert d53_legpatch.install()
    sys.argv = argv
    import d52_record
    d52_record.main()


if __name__ == "__main__":
    main()
