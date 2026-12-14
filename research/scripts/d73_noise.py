"""Design 73: sensor-noise robustness of the joint-residual identification (d72_identify) and guards (d70_cusum cap,
d72_cusum leg). Offline, numpy only. Three parts:

ident  (N, simulation): i.i.d. Gaussian noise on the logged joint positions q (sd 0.01 m) and velocities v (sd 0.75 m) with
       m in LEVELS (SimDist's Go1 pretraining noise, config/system/go1.yaml, times m) added to every row of the design-71 and
       design-72 identification logs; the joint model stays the clean calibration fit; sequential rule of design 72.
guard  (N, simulation): the same noise on the design-67 fault records and design-68 fault-free records (cap logs 24-29,
       leg logs 36-41); calibration (drift, h) as deployed (clean records; read from the d70_irg_0 / d72_irg_0 evaluations);
       every record cut into 950-tick segments, CUSUM restarted per segment, switch when S > h at segment tick >= 250.
       False alarm = fault segment that switches; detection = fault-free segment that switches.
real   (R, hardware): the 28 walking episodes of the healthy Go1 (2026-10-11/12, SimDist planner, on-board PD with K_p 25 and
       K_d 1.0, no torque cap). Known K_d 1.0 replaces 0.5 in every torque formula. Ticks are scored only after normal steps
       (time step 15-25 ms). Sequential identification per episode (expected: none); guard per episode against each cap and
       leg calibration (expected: switch = detect "no fault" between 250 and 950 scored ticks; episodes with >= 950 guard
       ticks); validity: R^2 of the clean one-step joint model (no-fault torque) per joint.
Usage: d73_noise.py ident CALIB OUT.json LOGDIR...
       d73_noise.py guard CAP_ROOT LEG_ROOT CAP_EVAL LEG_EVAL OUT.json
       d73_noise.py real HDF5_ROOT CALIB CAP_EVAL LEG_EVAL OUT.json"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d70_cusum as C  # noqa: E402
import d71_identify as I  # noqa: E402
import d71_pilot as D  # noqa: E402
import d72_cusum as L  # noqa: E402
import d72_identify as Q  # noqa: E402
from d71_report import judge  # noqa: E402

SD_Q, SD_V = 0.01, 0.75
LEVELS = (0.0, 0.5, 1.0, 2.0)
SEG, MIN = 950, 250
CAP_LOGS, LEG_LOGS = range(24, 30), range(36, 42)
KD = 0.5


def noisy(p, level, key):
    if level == 0:
        return p
    rng = np.random.default_rng(zlib.crc32(f"{key}|{level}".encode()))
    p = np.array(p, np.float64, copy=True)
    p[:, C.Q] += rng.normal(0, SD_Q * level, p[:, C.Q].shape)
    p[:, C.V] += rng.normal(0, SD_V * level, p[:, C.V].shape)
    return p


def scores_kd(rec, W, S, H):
    """d71_pilot.scores with damping KD (0.5 in simulation, 1.0 on the October hardware)."""
    p, a, idx = rec
    q, v, y = p[idx, C.Q], p[idx, C.V], p[idx + 1, C.V]
    _, _, _, _, _, bn = D.P.features(p, a, idx, 0)
    w = W[np.arange(12)[None], bn]
    base = w[..., 1] * q + w[..., 2] * v + w[..., 3]
    out = {}
    for name, s, c in H:
        e = []
        for d in (0, 1):
            tau = np.clip(s * 25. * (.25 * a[idx - d] - q) - KD * v, -23.7 * c, 23.7 * c)
            e.append(((y - (w[..., 0] * tau + base)) / S) ** 2)
        out[name] = float(np.minimum(*e).sum())
    return out


D.scores = scores_kd  # d72_identify.sequential looks it up at call time


def cap_flags(W, S, cap, p, a, t):
    """d70_cusum.joint_score with damping KD; (informative, faulty) for transitions t-1 -> t."""
    p0, p1, a0, a1 = p[t - 1], p[t], a[t - 1], a[t - 2]
    q, v, y = p0[:, C.Q], p0[:, C.V], p1[:, C.V]
    w = W[np.arange(12)[None], C.bins_of(p0)]
    base = w[..., 1] * q + w[..., 2] * v + w[..., 3]
    lim = 23.7 * cap
    ef, ec, bind = [], [], np.zeros(q.shape, bool)
    for aa in (a0, a1):
        tau = 25. * (.25 * aa - q) - KD * v
        ef.append(((y - (w[..., 0] * tau + base)) / S) ** 2)
        ec.append(((y - (w[..., 0] * np.clip(tau, -lim, lim) + base)) / S) ** 2)
        bind |= np.abs(tau) > lim
    s = np.where(bind, np.minimum(*ec) - np.minimum(*ef), 0.0).sum(1)
    info = bind.any(1)
    return info, info & (s < -C.CUT)


def leg_flags(W, S, g, p, a, t):
    p0, p1, a0, a1 = p[t - 1], p[t], a[t - 1], a[t - 2]
    q, v, y = p0[:, C.Q], p0[:, C.V], p1[:, C.V]
    w = W[np.arange(12)[None], C.bins_of(p0)]
    base = w[..., 1] * q + w[..., 2] * v + w[..., 3]
    ef, eg = [], []
    for aa in (a0, a1):
        u = 25. * (.25 * aa - q)
        ef.append(((y - (w[..., 0] * (u - KD * v) + base)) / S) ** 2)
        eg.append(((y - (w[..., 0] * (g * u - KD * v) + base)) / S) ** 2)
    s = np.where((g < 1)[None], np.minimum(*eg) - np.minimum(*ef), 0.0).sum(1)
    return np.ones(len(t), bool), s < -L.CUT


def first_switch(info, faulty, drift, h):
    s = 0.0
    for k, (i, f) in enumerate(zip(info, faulty)):
        if i:
            s = max(0.0, s - float(f) - drift)
        if k + 1 >= MIN and s > h:
            return k
    return -1


def guard_ticks(active):
    count, idx = 0, []
    for t in range(1, len(active)):
        count = count + 1 if active[t] else 0
        if count >= 29:
            idx.append(t)
    return np.asarray(idx, int)


def calibrations(cap_eval, leg_eval):
    cap, leg = {}, {}
    for log in CAP_LOGS:
        g = json.loads((Path(cap_eval) / str(log) / "d70_irg_0" / "planner_eval.json").read_text())["protocol"]["guard"]
        c = g["repair_calibration"]
        m = json.loads(C.MODELS.read_text())[str(log)]
        cap[log] = dict(W=np.asarray(m["W"]), S=np.asarray(m["S"]), cap=float(c["cap"]), drift=c["drift"], h=c["h"])
    W, S = L.load_model()
    for log in LEG_LOGS:
        g = json.loads((Path(leg_eval) / str(log) / "d72_irg_0" / "planner_eval.json").read_text())["protocol"]["guard"]
        c = g["repair_calibration"]
        leg[log] = dict(W=W, S=S, g=np.asarray(g["guard_gains"], np.float64), drift=c["drift"], h=c["h"])
    return cap, leg


def part_ident(calib, out, dirs):
    W, S = D.fit_applied(I.calibration(Path(calib)))
    H = D.hypotheses()
    res = {}
    for level in LEVELS:
        rows = {}
        for root in dirs:
            for d in sorted(x for x in Path(root).iterdir() if x.is_dir()):
                recs = []
                for s in ("s03", "s06"):
                    f = d / s / "observations.npz"
                    if f.exists():
                        p, a, idx = I.load(d / s)
                        with np.load(f) as z:
                            ep = z["episode"]
                        recs.append((s, (noisy(p, level, f"{d.name}/{s}"), a, idx), ep))
                r = Q.sequential(W, S, H, recs)
                kind = d.name.split("_")[0]
                r["ok"] = bool(all(judge(kind, r["decision"])))
                rows[f"{Path(root).parent.name}/{d.name}"] = r
        ok = sum(r["ok"] for r in rows.values())
        ticks = [r["ticks"] for r in rows.values()]
        res[str(level)] = dict(correct=ok, n=len(rows), undecided=sum(r["undecided"] for r in rows.values()),
                               median_ticks=float(np.median(ticks)), max_ticks=int(max(ticks)),
                               wrong={k: (r["decision"], r["ratio"]) for k, r in rows.items() if not r["ok"]}, logs=rows)
        print(f"ident level {level}: {ok}/{len(rows)} correct, undecided {res[str(level)]['undecided']}, "
              f"median ticks {np.median(ticks):.0f}, max {max(ticks)}, wrong {res[str(level)]['wrong']}", flush=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float) + "\n")


def segment_rates(flagger, cal, dirs, level):
    hits, n = 0, 0
    for d in dirs:
        with np.load(d / "observations.npz") as z:
            p, a, ep, st = z["proprio"].astype(np.float64), z["actions"].astype(np.float64), z["episode"], z["settling"]
        active = np.zeros(len(ep), bool)
        active[1:] = (~st[1:]) & (ep[1:] == ep[:-1])
        t = guard_ticks(active)
        p = noisy(p, level, f"{d.parent.name}/{d.name}")
        info, faulty = flagger(p, a, t)
        for s in range(0, len(t) - SEG + 1, SEG):
            n += 1
            hits += first_switch(info[s:s + SEG], faulty[s:s + SEG], cal["drift"], cal["h"]) >= 0
    return hits, n


def part_guard(cap_root, leg_root, cap_eval, leg_eval, out):
    cap, leg = calibrations(cap_eval, leg_eval)
    res = {}
    for level in LEVELS:
        row = {}
        for kind, cals, root in (("cap", cap, Path(cap_root)), ("leg", leg, Path(leg_root))):
            per = {}
            for log, cal in cals.items():
                if kind == "cap":
                    fl = lambda p, a, t, c=cal: cap_flags(c["W"], c["S"], c["cap"], p, a, t)  # noqa: E731
                    fault = [root / "own67" / str(log) / s for s in ("s03", "s06")]
                    free = [root / "own68free" / str(log) / s for s in ("s03", "s06")]
                else:
                    fl = lambda p, a, t, c=cal: leg_flags(c["W"], c["S"], c["g"], p, a, t)  # noqa: E731
                    fault = sorted((root / "own67" / str(log)).glob("s0[36]_*"))
                    free = sorted((root / "own68free" / str(log)).glob("s0[36]_*"))
                fa, nf = segment_rates(fl, cal, fault, level)
                de, ng = segment_rates(fl, cal, free, level)
                per[log] = dict(false_alarm=fa, fault_segments=nf, detect=de, free_segments=ng)
            fa, nf = sum(v["false_alarm"] for v in per.values()), sum(v["fault_segments"] for v in per.values())
            de, ng = sum(v["detect"] for v in per.values()), sum(v["free_segments"] for v in per.values())
            row[kind] = dict(false_alarm_rate=fa / nf, detect_rate=de / ng, false_alarm=fa, fault_segments=nf, detect=de,
                             free_segments=ng, per_log=per)
            print(f"guard level {level} {kind}: false alarm {fa}/{nf}, detection {de}/{ng}, per log "
                  f"{[(l, v['false_alarm'], v['detect']) for l, v in per.items()]}", flush=True)
        res[str(level)] = row
    Path(out).write_text(json.dumps(res, indent=1, default=float) + "\n")


def load_real(f):
    import h5py
    with h5py.File(f, "r") as h:
        p, a, t = h["proprio_obs"][:].astype(np.float64), h["actions"][:].astype(np.float64), h["time"][:]
    dt = np.diff(t) / 1e9
    ok = np.zeros(len(t), bool)
    ok[1:] = (dt >= 0.015) & (dt <= 0.025)  # ok[t]: the step t-1 -> t was normal
    count, idx = 0, []
    for k in range(1, len(t) - 1):
        count = count + 1 if ok[k] else 0
        if count >= 3 and ok[k + 1]:
            idx.append(k)
    return p, a, np.asarray(idx, int), ok


def part_real(h5root, calib, cap_eval, leg_eval, out):
    global KD
    KD = 1.0
    W, S = D.fit_applied(I.calibration(Path(calib)))
    H = D.hypotheses()
    cap, leg = calibrations(cap_eval, leg_eval)
    files = sorted(Path(h5root).glob("*/*.hdf5"))
    res, r2 = {}, []
    for f in files:
        p, a, idx, ok = load_real(f)
        name = f"{f.parent.name}/{f.stem}"
        row = dict(ticks=int(len(idx)))
        if len(idx) >= 50:
            row["ident"] = Q.sequential(W, S, H, [("real", (p, a, idx), np.zeros(len(p), int))])
            q, v, y = p[idx, C.Q], p[idx, C.V], p[idx + 1, C.V]
            _, _, _, _, _, bn = D.P.features(p, a, idx, 0)
            w = W[np.arange(12)[None], bn]
            pred = w[..., 0] * (25. * (.25 * a[idx] - q) - KD * v) + w[..., 1] * q + w[..., 2] * v + w[..., 3]
            row["r2"] = (1 - ((y - pred) ** 2).mean(0) / y.var(0)).tolist()
            row["resid_over_S"] = ((y - pred).std(0) / S).tolist()
            r2.append(row["r2"])
        t = guard_ticks(ok)
        row["guard_ticks"] = int(len(t))
        if len(t) >= SEG:
            sw = {}
            for kind, cals in (("cap", cap), ("leg", leg)):
                for log, c in cals.items():
                    info, faulty = (cap_flags(c["W"], c["S"], c["cap"], p, a, t) if kind == "cap"
                                    else leg_flags(c["W"], c["S"], c["g"], p, a, t))
                    sw[f"{kind}{log}"] = first_switch(info[:SEG], faulty[:SEG], c["drift"], c["h"])
            row["guard_switch"] = sw
        res[name] = row
        i = row.get("ident", {})
        print(f"real {name}: ticks {len(idx)} ident {i.get('decision')} ratio {i.get('ratio', float('nan')):.3f} "
              f"after {i.get('ticks')} | guard {row.get('guard_switch')}", flush=True)
    summary = dict(episodes=len(files), identified=sum("ident" in r for r in res.values()),
                   none=sum(r.get("ident", {}).get("decision") == "none" for r in res.values()),
                   median_r2=np.median(np.asarray(r2), axis=0).tolist() if r2 else None,
                   guard_episodes=sum("guard_switch" in r for r in res.values()))
    for kind in ("cap", "leg"):
        sw = [v for r in res.values() if "guard_switch" in r for k, v in r["guard_switch"].items() if k.startswith(kind)]
        summary[f"{kind}_detect"] = (sum(x >= 0 for x in sw), len(sw))
    print("real summary", summary, flush=True)
    Path(out).write_text(json.dumps(dict(summary=summary, episodes=res), indent=1, default=float) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ident":
        part_ident(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif cmd == "guard":
        part_guard(*sys.argv[2:7])
    elif cmd == "real":
        part_real(*sys.argv[2:7])
