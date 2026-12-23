"""Design 114 (offline, no GPU): d90_extract.py with model F recalibrated on start-varied student calibration walks.
Per condition (n, 0) and replicate (A = calibration seeds 1-2, B = seeds 3-4 of each type), model F_V = d71_pilot.fit_applied on the
walks CAL/{vnom,vcap40,vall75}_{cond}_{seed} (nominal; cap 0.4; all-joint K_p 0.75; design-37 start variation, 70 s per speed),
in place of the single unvaried design-101 walk per type and replicate. Everything else (hypotheses, fine cap grid, per-tick scores,
output keys) is d90_extract.py unchanged, so d90_lib.Scores, d102_dev.py and d100_identify.py read the output as before.
Usage (simdist image): d114_extract.py CAL OUT.npz LOGDIR:PATTERN[,PATTERN...] ..."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d71_identify as I  # noqa: E402
import d71_pilot as D  # noqa: E402
import d78_identify as T  # noqa: E402
from d90_extract import tick_scores  # noqa: E402

TYPES = (("vnom", np.ones(12), 1.0), ("vcap40", np.ones(12), 0.4), ("vall75", np.full(12, 0.75), 1.0))


def model(cal, cond, rep):
    items, names = [], []
    for t, s, c in TYPES:
        dirs = sorted(d for d in Path(cal).glob(f"{t}_{cond}_*") if (d / "finished.txt").exists())
        assert len(dirs) == 4, (t, cond, [d.name for d in dirs])
        for d in dirs[:2] if rep == "A" else dirs[2:]:
            names.append(d.name)
            items += [(I.load(d / sp), (s, c)) for sp in ("s03", "s06")]
    print(f"model F_V {cond} {rep}: {names}", flush=True)
    return D.fit_applied(items)


def main():
    cal, out = Path(sys.argv[1]), Path(sys.argv[2])
    F, H = T.fine("cap"), D.hypotheses()
    models = {(c, r): model(cal, c, r) for c in "n0" for r in "AB"}
    res = dict(fine_caps=np.array([h[2] for h in F]), coarse_names=np.array([h[0] for h in H]))
    for spec in sys.argv[3:]:
        root, pats = spec.split(":")
        for d in sorted({x for p in pats.split(",") for x in Path(root).glob(p) if x.is_dir()}):
            cond = d.name.split("_")[1]
            for s in ("s03", "s06"):
                with np.load(d / s / "observations.npz") as o:
                    st, f = o["settling"].astype(bool), o["fall_after"].astype(bool)
                rec, key = I.load(d / s), f"{d.name}/{s}"
                res[f"{key}/tick"] = rec[2].astype(np.int32)
                res[f"{key}/walk"] = np.cumsum(~st).astype(np.int32)
                res[f"{key}/fall"] = np.cumsum(f & ~st).astype(np.int32)
                res[f"{key}/setfall"] = np.cumsum(f & st).astype(np.int32)
                for r in "AB":
                    W, S = models[(cond, r)]
                    res[f"{key}/{r}/fine"] = tick_scores(rec, W, S, F)
                    res[f"{key}/{r}/coarse"] = tick_scores(rec, W, S, H)
            print(d.name, "done", flush=True)
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    main()
