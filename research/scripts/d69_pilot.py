"""Pre-registration pilot for design 69 (simulated records only, no evaluation data): compare recovery-detection scores and
threshold horizons offline on the design-67 fault records (own67) and design-68 fault-free records (own68free).
Scores per walking tick (same windows as the deployed guard, d51/d54 stream):
  plain : loss(fault-equivalent(a)) - loss(a)                                   (designs 42-68)
  glr   : min over delay hypotheses d in {0, 1 step} of loss(fault-equivalent(a_d)) - min_d loss(a_d)
          (a_1 = the commanded actions shifted by one tick: what a robot with a one-step command delay executed)
CUSUM with drift = midpoint of the pooled means; threshold h from the fault records either over the full record (design 68)
or over horizon-T segments (T = 950 walking ticks, the evaluation trial length), each segment starting at S = 0.
Leave-one-record-out: h from the other fault records, then the held-out fault record's segments give the false-trip
fraction and the held-out speed's fault-free segments the detection fraction within T."""
import json
import sys
from pathlib import Path

import jax
import numpy as np
from simdist.utils import paths
from simdist.utils.model import load_model_from_ckpt

sys.path.insert(0, "/experiment")
import leg_fault  # noqa: E402
from d42_switch import LossSwitch  # noqa: E402

T = 950
CHUNK = 256


def windows(directory):
    with np.load(directory / "observations.npz") as d:
        p, e, a, c = [d[k] for k in ("proprio", "extero", "actions", "commands")]
        ep, settling = d["episode"], d["settling"]
    active = np.zeros(len(ep), bool)
    active[1:] = (~settling[1:]) & (ep[1:] == ep[:-1])
    count, valid = 0, []
    for t in range(1, len(ep)):
        count = count + 1 if active[t] else 0
        if count >= 29:
            valid.append(t)
    windows.episode = ep
    return p, e, c, a, np.asarray(valid)


def scores(sw, kind, cfg_fault, directory):
    p, e, c, a, idx = windows(directory)
    out = {"plain": [], "glr": [], "informative": []}
    for s in range(0, len(idx), CHUNK):
        t = idx[s:s + CHUNK]
        n = len(t)
        tt = np.pad(t, (0, CHUNK - n), mode="edge")
        w = tt[:, None] + np.arange(-28, 1)
        P, E, C = p[w], e[w], c[w]
        prev = a[w - 1]  # acts_hist[-1] at tick k is the action of tick k-1
        q, v = P[:, :-1, sw.q], P[:, :-1, sw.v]
        losses, informative = {}, None
        for d, act in ((0, prev[:, 1:]), (1, prev[:, :-1])):
            if kind == "cap":
                tau = 25. * (.25 * act - q) - .5 * v
                eq = (q + (np.clip(tau, -23.7 * cfg_fault, 23.7 * cfg_fault) + .5 * v) / 25.) / .25
            else:
                eq = leg_fault.equivalent(act, q, v, np.asarray(cfg_fault, np.float64))
            if d == 0:
                if kind == "cap":  # the cap binds somewhere in the window (float round-trips make eq != act everywhere)
                    informative = np.any(np.abs(tau) > 23.7 * cfg_fault, axis=(1, 2))[:n]
                else:
                    informative = np.any(np.abs(eq - act) > 1e-4, axis=(1, 2))[:n]
            losses[("free", d)] = np.asarray(sw.loss(P, E, C, act.astype(np.float32)))[:n]
            losses[("fault", d)] = np.asarray(sw.loss(P, E, C, eq.astype(np.float32)))[:n]
        out["plain"].append(losses[("fault", 0)] - losses[("free", 0)])
        out["informative"].append(informative.astype(np.float64))
        out["glr"].append(np.minimum(losses[("fault", 0)], losses[("fault", 1)]) -
                          np.minimum(losses[("free", 0)], losses[("free", 1)]))
    res = {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}
    if len(sys.argv) > 3:  # save per-tick scores with the tick and episode index (diagnostic)
        Path(sys.argv[3]).mkdir(exist_ok=True)
        np.savez_compressed(Path(sys.argv[3]) / f"{directory.parent.parent.name}_{directory.parent.name}_{directory.name}.npz",
                            tick=idx, episode=windows.episode[idx], **res)
    return res


def cusum_top(x, drift):
    s, top = 0.0, 0.0
    for v in x:
        s = max(0.0, s + v - drift)
        top = max(top, s)
    return top


def segments(x, width=T):
    return [x[i:i + width] for i in range(0, len(x) - width + 1, width)]


def analyse(fault, free, names, fault_info=None, free_info=None):
    if fault_info is not None:
        # informative-tick CUSUM: drift subtracted only where the two hypotheses differ (elsewhere the score is exactly 0)
        cf, cg = np.concatenate(fault), np.concatenate(free)
        mf, mg = np.concatenate(fault_info) > 0, np.concatenate(free_info) > 0
        mu1, mu0 = cf[mf].mean(), cg[mg].mean()
        d = 0.5 * (mu1 + mu0)
        fault = [x - d * i for x, i in zip(fault, fault_info)]
        free = [x - d * i for x, i in zip(free, free_info)]
        res = analyse_plain(fault, free, names, drift=0.0)
        res.update(mu_fault_info=mu1, mu_free_info=mu0, info_fault=float(mf.mean()), info_free=float(mg.mean()))
        return res
    return analyse_plain(fault, free, names)


def analyse_plain(fault, free, names, drift=None):
    mu1, mu0 = np.concatenate(fault).mean(), np.concatenate(free).mean()
    d = 0.5 * (mu1 + mu0) if drift is None else drift
    res = dict(mu_fault=mu1, mu_free=mu0, gap_sd=(mu0 - mu1) / np.concatenate(fault).std(),
               block_overlap=float(np.mean([b.mean() > d for x in fault for b in segments(x, 250)])))
    for horizon in ("full", "T"):
        trips, detect = [], []
        for i in range(len(fault)):
            others = [x for j, x in enumerate(fault) if j != i] or fault
            pool = others if horizon == "full" else [s for x in others for s in segments(x)]
            h = max(cusum_top(x, d) for x in pool)
            trips += [cusum_top(s, d) > h for s in segments(fault[i])]
            speed = names[i].split("_")[0]
            detect += [cusum_top(s, d) > h for x, n in zip(free, names) if n.split("_")[0] == speed for s in segments(x)]
        res[horizon] = dict(false_trip=float(np.mean(trips)), detect=float(np.mean(detect)), n_fault=len(trips), n_free=len(detect))
    return res


def main():
    m, cfg, _ = load_model_from_ckpt(str(Path(paths.get_model_checkpoints_dir()) / "go1_paper"), 368920)
    sw = LossSwitch(m, cfg, 1, 1.0)
    report = {}
    only = sys.argv[2] if len(sys.argv) > 2 else None
    for kind, root, logs in (("cap", Path("/cap"), range(24, 30)), ("leg", Path("/leg"), range(36, 42))):
        if only and kind != only:
            continue
        for log in logs:
            g = json.loads((root / "eval" / str(log) / "d68_irg_0" / "planner_eval.json").read_text())["protocol"]["guard"]
            cfg_fault = g["guard_cap"] if kind == "cap" else g["guard_gains"]
            fdirs = sorted(d for d in (root / "own67" / str(log)).iterdir() if (d / "observations.npz").exists())
            free_dirs = sorted(d for d in (root / "own68free" / str(log)).iterdir() if (d / "observations.npz").exists())
            names = [d.name for d in fdirs]
            sf = [scores(sw, kind, cfg_fault, d) for d in fdirs]
            sg = [scores(sw, kind, cfg_fault, d) for d in free_dirs]
            report[f"{kind}_{log}"] = {k: analyse([x[k] for x in sf], [x[k] for x in sg], names) for k in ("plain", "glr")}
            report[f"{kind}_{log}"]["informative"] = analyse([x["plain"] for x in sf], [x["plain"] for x in sg], names,
                                                             [x["informative"] for x in sf], [x["informative"] for x in sg])
            print(kind, log, json.dumps(report[f"{kind}_{log}"], default=float), flush=True)
    Path(sys.argv[1] if len(sys.argv) > 1 else "/work/pilot.json").write_text(json.dumps(report, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
