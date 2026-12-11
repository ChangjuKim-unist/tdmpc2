"""Design 66: one Go1 log as d54_collect_log.py (fault from D53_LEG, cap from --alpha) with the sim-to-real nuisances of
D66_NUISANCE (d66_nuisance: friction, trunk mass, action delay) applied to the simulator before it is built."""
import sys
from pathlib import Path

from simdist.utils import paths

import d53_legpatch
import d66_nuisance


def main():
    argv = list(sys.argv)
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [argv[0], "--headless"]
    import simulate_batch  # noqa: F401  (starts the Isaac app)
    assert d53_legpatch.install()
    assert d66_nuisance.install(simulate_batch)
    import d36_validate
    import os
    import d66_validate
    os.environ["D66_DELAY"] = str(d66_nuisance.parse(os.environ.get("D66_NUISANCE")).get("act_delay_steps", 0))
    d36_validate.validate = d66_validate.validate
    sys.argv = argv
    import d36_collect
    d36_collect.run(d36_collect.parse_args())


if __name__ == "__main__":
    main()
