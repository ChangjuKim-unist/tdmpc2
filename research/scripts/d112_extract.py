"""Design 112 (offline, no GPU): per-tick coarse scores (the 37 design-71 hypotheses) of Go1 student logs under three residual models,
each per condition (n, 0) and fitted with the true applied torque (d71_pilot.fit_applied):
  F  model F unchanged: design-101 student calibration walks nominal + cap 0.4 + all-joint K_p 0.75, replicate A
     (= d90_extract.model with C74 = C75 = CALIB);
  L  model F refitted together with the student leg-paralysis calibration walks LCAL/lcal{LEG}_{cond}_* (every one of the
     condition; K_p 0 on the leg's three joints, cap 1) -- the design-112 model;
  C  (recorded only) model F, except that each leg-K_p-0 hypothesis {LEG}0.00 is scored with a model fitted on that leg's
     calibration walks alone (residual scale S of model F, so that the scores stay comparable).
Output (d90_lib.Scores-compatible): per log NAME_{cond}_{seed} and speed (s03, s06): tick, walk, fall, setfall as d90_extract, and
F/coarse, L/coarse, C/coarse (scored ticks x 37); fine_caps and coarse_names as d90_extract.
Usage (simdist image): d112_extract.py CALIB LCAL OUT.npz LOGDIR:PATTERN[,PATTERN...] ..."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d71_identify as I  # noqa: E402
import d71_pilot as D  # noqa: E402
import d77_identify as M  # noqa: E402
import d78_identify as T  # noqa: E402
from d90_extract import tick_scores  # noqa: E402

LEGS = D.LEGS  # FR, FL, RR, RL


def leg_setting(leg):
    s = np.ones(12)
    i = LEGS.index(leg)
    s[3 * i:3 * i + 3] = 0.0
    return s, 1.0


def models(calib, lcal, cond):
    b74, b75, one = M.S74[(cond, "A")], M.S75[(cond, "A")], np.ones(12)
    base = (M.walk(calib, f"nom_{cond}_{b75 + 1}", (one, 1.0)) + M.walk(calib, f"cap40_{cond}_{b75 + 2}", (one, 0.4))
            + M.walk(calib, f"all75_{cond}_{b74 + 3}", (np.full(12, 0.75), 1.0)))
    legs = {}
    for leg in LEGS:
        dirs = sorted(d for d in Path(lcal).glob(f"lcal{leg}_{cond}_*") if (d / "finished.txt").exists())
        assert len(dirs) >= 1, (leg, cond)
        legs[leg] = [(I.load(d / s), leg_setting(leg)) for d in dirs for s in ("s03", "s06")]
        print(f"model {cond}: {leg} calibration logs {[d.name for d in dirs]}", flush=True)
    F = D.fit_applied(base)
    L = D.fit_applied(base + [x for leg in LEGS for x in legs[leg]])
    C = {leg: D.fit_applied(legs[leg])[0] for leg in LEGS}
    return F, L, C


def main():
    calib, lcal, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    H = D.hypotheses()
    names = [h[0] for h in H]
    legcol = {leg: names.index(f"{leg}0.00") for leg in LEGS}
    mods = {c: models(calib, lcal, c) for c in "n0"}
    res = dict(fine_caps=np.array([h[2] for h in T.fine("cap")]), coarse_names=np.array(names))
    for spec in sys.argv[4:]:
        root, pats = spec.split(":")
        for d in sorted({x for p in pats.split(",") for x in Path(root).glob(p) if x.is_dir()}):
            cond = d.name.split("_")[1]
            (WF, SF), (WL, SL), WC = mods[cond]
            for s in ("s03", "s06"):
                with np.load(d / s / "observations.npz") as o:
                    st, f = o["settling"].astype(bool), o["fall_after"].astype(bool)
                rec, key = I.load(d / s), f"{d.name}/{s}"
                res[f"{key}/tick"] = rec[2].astype(np.int32)
                res[f"{key}/walk"] = np.cumsum(~st).astype(np.int32)
                res[f"{key}/fall"] = np.cumsum(f & ~st).astype(np.int32)
                res[f"{key}/setfall"] = np.cumsum(f & st).astype(np.int32)
                jF = tick_scores(rec, WF, SF, H)
                jC = jF.copy()
                for leg, i in legcol.items():
                    jC[:, i] = tick_scores(rec, WC[leg], SF, [H[i]])[:, 0]
                res[f"{key}/F/coarse"] = jF
                res[f"{key}/L/coarse"] = tick_scores(rec, WL, SL, H)
                res[f"{key}/C/coarse"] = jC
            print(d.name, "done", flush=True)
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    main()
