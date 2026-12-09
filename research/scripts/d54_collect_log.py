"""Design 54: one Go1 fault log (d36_collect.py, unchanged) with the one-leg K_p fault of D53_LEG; validation from
d54_validate.py (the leg's stiffness is expected to be lowered)."""
import sys
from pathlib import Path

from simdist.utils import paths

import d53_legpatch


def main():
    argv = list(sys.argv)
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [argv[0], "--headless"]
    import simulate_batch  # noqa: F401  (starts the Isaac app)
    assert d53_legpatch.install()
    import d36_validate
    import d54_validate
    d36_validate.validate = d54_validate.validate
    sys.argv = argv
    import d36_collect
    d36_collect.run(d36_collect.parse_args())


if __name__ == "__main__":
    main()
