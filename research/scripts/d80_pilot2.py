"""Pre-registration pilot 2 for design 80 (unregistered, existing simulation logs only): does dropping the scored ticks near a
fall reduce the spread of the stage-2 size under the nuisances, and does the known-size offset walk (d80_pilot) then work?
A tick t is dropped when its episode ends within M ticks after t (pre-fall) or began less than M ticks before t (post-reset);
the last episode of each speed (ended by the log end, not a fall) keeps its pre-end ticks. M in {0, 25, 50, 100} (0 = design 78).
Model, offset walks and test logs as d80_pilot (main calibration, replicates A and B; cap48 / all60 / legRL40 offsets).
Usage (in the simdist image): d80_pilot2.py C74 C75 L77 L78 OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d75_identify as E  # noqa: E402
import d77_identify as M  # noqa: E402
import d78_identify as T  # noqa: E402
from d80_pilot import FAMILY, KNOWN, TEST  # noqa: E402

MARGINS = (0, 25, 50, 100)


def trim(recs, m):
    out, kept, total = [], 0, 0
    for sp, (p, a, idx), ep in recs:
        total += len(idx)
        if m:
            change = np.nonzero(ep[1:] != ep[:-1])[0] + 1  # first tick of each new episode
            starts = np.concatenate([[0], change])
            ends = np.concatenate([change, [len(ep) + 10 ** 6]])  # last episode: no fall at the end
            k = np.searchsorted(starts, idx, side="right") - 1
            keep = (ends[k] - idx > m) & (idx - starts[k] >= m)
            idx = idx[keep]
        kept += len(idx)
        out.append((sp, (p, a, idx), ep))
    return out, kept / max(total, 1)


def main():
    c74, c75, l77, l78, out = (Path(x) for x in sys.argv[1:6])
    logs = [(n, c, recs) for n, c, recs in E.test_logs([l77, l78]) if n.split("_")[0] in KNOWN or n.split("_")[0] in TEST]
    res = {}
    for rep in ("A", "B"):
        for cond in "n0":
            W, S = M.models(c74, c75, cond, rep)["main"]
            for m in MARGINS:
                size = {}
                for name, c, recs in logs:
                    if c != cond:
                        continue
                    kind = name.split("_")[0]
                    cls, t = KNOWN.get(kind) or TEST[kind]
                    r, frac = trim(recs, m)
                    size[name] = dict(kind=kind, err=T.stage2(W, S, r, cls)["size"] - t, kept=frac)
                offs = {k: [v["err"] for v in size.values() if v["kind"] == k] for k in KNOWN}
                for kind, (cls, t) in TEST.items():
                    raw = [v["err"] for v in size.values() if v["kind"] == kind]
                    kept = [v["kept"] for v in size.values() if v["kind"] == kind]
                    o = offs[FAMILY[cls]]
                    cor = [x - y for x in raw for y in o]
                    res[f"{rep}_{cond}_{m}_{kind}"] = dict(raw=raw, offsets=o, corrected=cor, kept=kept)
                    print(f"{rep} {cond} M={m:3d} {kind:8s} raw {' '.join(f'{x:+.2f}' for x in raw)} "
                          f"(|e| {np.mean(np.abs(raw)):.3f}) | offsets {' '.join(f'{x:+.2f}' for x in o)} | corrected |e| mean "
                          f"{np.mean(np.abs(cor)):.3f} max {np.max(np.abs(cor)):.2f} | kept {min(kept):.2f}-{max(kept):.2f}", flush=True)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
