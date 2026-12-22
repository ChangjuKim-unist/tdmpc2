"""Design 111: merge d90_extract.py score files of different runs (same hypotheses and cap grid, disjoint logs) into one file.
Usage (simdist image): d111_merge.py OUT.npz IN.npz [IN.npz ...]"""
import sys

import numpy as np

out = {}
for p in sys.argv[2:]:
    with np.load(p) as z:
        for k in z.files:
            if k in ("fine_caps", "coarse_names"):
                if k in out:
                    assert np.array_equal(out[k], z[k]), k
                out[k] = z[k]
            else:
                assert k not in out, k
                out[k] = z[k]
np.savez_compressed(sys.argv[1], **out)
print(f"D111 merged {len(sys.argv) - 2} files into {sys.argv[1]}: {len({k.split('/')[0] for k in out if '/' in k})} logs")
