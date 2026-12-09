"""Design 53: DAgger labelling (d41_collect.py, unchanged) with the one-leg K_p fault of D53_LEG in the labelling simulator."""
import sys
from pathlib import Path

from simdist.utils import paths

import d53_legpatch


def main():
    argv = list(sys.argv)
    sys.path.insert(0, str(Path(paths.SIMDIST_ROOT_PATH) / "scripts"))
    sys.argv = [argv[0], "--headless"]
    import simulate_batch  # noqa: F401  (starts the Isaac app; d41_collect reuses the module)
    assert d53_legpatch.install()
    sys.argv = argv
    import d41_collect
    d41_collect.main()
    print(f"D53 collect draws: {len(d53_legpatch.LOG)}", flush=True)


if __name__ == "__main__":
    main()
