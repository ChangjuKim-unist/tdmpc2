"""Pre-registration pilot 3 for design 80 (unregistered, existing logs): is the stage-2 size spread under the nuisances random
(shrinks with more data from the same robot) or log-specific? Per kind and condition: size from each log, from each speed of
each log (s03 / s06 alone), and from the three logs pooled (about three times the data); offset from the three cap48 logs
pooled. Model as d80_pilot (main calibration, replicates A and B). Usage: d80_pilot3.py C74 C75 L77 L78"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d75_identify as E  # noqa: E402
import d77_identify as M  # noqa: E402
import d78_identify as T  # noqa: E402

KINDS = {"cap33": .33, "cap37": .37, "cap43": .43, "cap48": .48}


def main():
    c74, c75, l77, l78 = (Path(x) for x in sys.argv[1:5])
    logs = [(n, c, recs) for n, c, recs in E.test_logs([l77, l78]) if n.split("_")[0] in KINDS]
    for rep in ("A", "B"):
        for cond in "n0":
            W, S = M.models(c74, c75, cond, rep)["main"]
            pooled = {}
            for kind, t in KINDS.items():
                group = [recs for n, c, recs in logs if c == cond and n.split("_")[0] == kind]
                each = [T.stage2(W, S, r, "cap")["size"] - t for r in group]
                speed = [[T.stage2(W, S, [x], "cap")["size"] - t for x in r] for r in group]
                pooled[kind] = T.stage2(W, S, [x for r in group for x in r], "cap")["size"] - t
                print(f"{rep} {cond} {kind} logs {' '.join(f'{x:+.2f}' for x in each)} | per speed (s03/s06) "
                      f"{' '.join('/'.join(f'{y:+.2f}' for y in s) for s in speed)} | pooled {pooled[kind]:+.2f}", flush=True)
            off = pooled["cap48"]
            print(f"{rep} {cond} pooled corrected (pooled cap48 offset {off:+.2f}): " +
                  " ".join(f"{k} {pooled[k] - off:+.2f}" for k in ("cap33", "cap37", "cap43")), flush=True)


if __name__ == "__main__":
    main()
