"""Design 75 (design 74 with the calibration settings nominal, cap 0.4, all-joint K_p 0.35): joint-residual identification with a joint model fitted on a small calibration set collected on the target
robot under known actuator settings (the simulation stand-in for a short real-robot calibration walk).

Calibration set (replicate A or B, condition n = design-66 nuisances or 0 = none): three walks of the unadapted MPPI, 70 s per
speed (0.3, 0.6 m/s): nominal (K_p 1, cap 1.0), torque cap 0.4, all-joint K_p 0.35 (about 7 min in total). The joint model
(d71_pilot.fit_applied: per joint and gait-phase bin, v[t+1] = w . [tau_applied, q, v, 1], true applied torque of the known
setting) is fitted on that set alone. Test: the 48 design-71/72 logs, each identified with the model of its own condition
(main arm, per replicate), sequential rule of design 72 (d72_identify.sequential), hypotheses of design 71.
Secondary arms: nominal walk only; first half of every calibration walk (3.5 min); the other condition's model (mismatch);
the design-55/64 calibration of designs 71-73 (reference). R^2 of each model on the test fault-free logs of its condition.
Usage: d74_identify.py CALIB_LOGS LARGE_CALIB OUT.json TEST_LOGDIR...   (CALIB_LOGS holds SETTING_COND_SEED/s03,s06)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d70_cusum as C  # noqa: E402
import d71_identify as I  # noqa: E402
import d71_pilot as D  # noqa: E402
import d72_identify as Q  # noqa: E402
from d71_report import judge  # noqa: E402

SEEDS = {("n", "A"): 7900, ("0", "A"): 8100, ("n", "B"): 7910, ("0", "B"): 8110}
SETTINGS = {"nom": (np.ones(12), 1.0), "cap40": (np.ones(12), 0.4), "all35": (np.full(12, 0.35), 1.0)}


def calib_items(root, cond, rep, settings, half=False):
    items = []
    for i, s in enumerate(("nom", "cap40", "all35")):
        if s not in settings:
            continue
        d = Path(root) / f"{s}_{cond}_{SEEDS[(cond, rep)] + i + 1}"
        for sp in ("s03", "s06"):
            p, a, idx = I.load(d / sp)
            if half:
                idx = idx[:len(idx) // 2]
            items.append(((p, a, idx), SETTINGS[s]))
    return items


def test_logs(dirs):
    out = []
    for root in dirs:
        for d in sorted(x for x in Path(root).iterdir() if x.is_dir()):
            recs = []
            for s in ("s03", "s06"):
                f = d / s / "observations.npz"
                if f.exists():
                    with np.load(f) as z:
                        ep = z["episode"]
                    recs.append((s, I.load(d / s), ep))
            out.append((d.name, d.name.split("_")[1], recs))
    return out


def r2(W, S, logs):
    E, Y = [], []
    for name, cond, recs in logs:
        if not name.startswith("nominal"):
            continue
        for _, (p, a, idx), _ in recs:
            q, v, y = p[idx, C.Q], p[idx, C.V], p[idx + 1, C.V]
            _, _, _, _, _, bn = D.P.features(p, a, idx, 0)
            w = W[np.arange(12)[None], bn]
            E.append(y - (w[..., 0] * (25. * (.25 * a[idx] - q) - .5 * v) + w[..., 1] * q + w[..., 2] * v + w[..., 3]))
            Y.append(y)
    if not E:
        return None
    E, Y = np.concatenate(E), np.concatenate(Y)
    return float(np.median(1 - (E ** 2).mean(0) / Y.var(0)))


def run_arm(models, logs, H, pick):
    rows = {}
    for name, cond, recs in logs:
        W, S = models[pick(cond)]
        r = Q.sequential(W, S, H, recs)
        r["ok"] = [bool(x) for x in judge(name.split("_")[0], r["decision"])]
        r["cond"] = cond
        rows[name] = r
    ok = sum(all(r["ok"]) for r in rows.values())
    ticks = [r["ticks"] for r in rows.values()]
    return dict(correct=ok, n=len(rows), undecided=sum(r["undecided"] for r in rows.values()),
                median_ticks=float(np.median(ticks)), max_ticks=int(max(ticks)), logs=rows,
                wrong={k: r["decision"] for k, r in rows.items() if not all(r["ok"])})


def main():
    calib, large, out, dirs = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
    H = D.hypotheses()
    logs = test_logs(dirs)
    res = {}
    W_large, S_large = D.fit_applied(I.calibration(large))
    for rep in ("A", "B"):
        variants = {}
        for cond in ("n", "0"):
            variants[("main", cond)] = D.fit_applied(calib_items(calib, cond, rep, SETTINGS))
            variants[("nominal_only", cond)] = D.fit_applied(calib_items(calib, cond, rep, ("nom",)))
            variants[("half", cond)] = D.fit_applied(calib_items(calib, cond, rep, SETTINGS, half=True))
        arms = {
            "main": run_arm({c: variants[("main", c)] for c in "n0"}, logs, H, lambda c: c),
            "nominal_only": run_arm({c: variants[("nominal_only", c)] for c in "n0"}, logs, H, lambda c: c),
            "half": run_arm({c: variants[("half", c)] for c in "n0"}, logs, H, lambda c: c),
            "mismatch": run_arm({c: variants[("main", c)] for c in "n0"}, logs, H, lambda c: "0" if c == "n" else "n"),
        }
        r2s = {f"{k}_{c}": r2(*variants[(k, c)], [x for x in logs if x[1] == c]) for k in ("main", "nominal_only", "half") for c in "n0"}
        res[rep] = dict(arms=arms, r2=r2s)
        for k, v in arms.items():
            print(f"replicate {rep} {k}: {v['correct']}/{v['n']}, undecided {v['undecided']}, median {v['median_ticks']:.0f}, "
                  f"max {v['max_ticks']}, wrong {v['wrong']}", flush=True)
        print(f"replicate {rep} R2 {r2s}", flush=True)
    ref = run_arm({"n": (W_large, S_large), "0": (W_large, S_large)}, logs, H, lambda c: c)
    res["large_reference"] = dict(arm=ref, r2={c: r2(W_large, S_large, [x for x in logs if x[1] == c]) for c in "n0"})
    print(f"large calibration reference: {ref['correct']}/{ref['n']}, R2 {res['large_reference']['r2']}", flush=True)
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
