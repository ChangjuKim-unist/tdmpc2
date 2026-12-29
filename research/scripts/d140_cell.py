"""Design 140 (registered): per-condition cell metrics (simdist image, run in a condition root after its test stage).
Per cell (fault) the session of the frozen method and four arms on the same evaluation seeds (units 0 and 1, offset OFF):
  session: leg decision (rule D T 50 a 0.85 m 1.02, model L, cumulative over the first set; d112_trigger.Series/first), else the
    design-117 identification (first-set class with the vote, second set if the first set said cap, size with the offset walk) and
    the design-127/136 route (routed/). Identification-walk falls = walking falls of the logs the method walks: before the leg decision
    if it fires; else the first set, the second set (s03 only, design 130) if the first set said cap, and the offset walk if the size is
    needed (confirmed cap or ALL). Stand-interval falls of the same logs are recorded apart. Decision time = walking seconds to the
    decision. Outcome per session: right / fallback (G) / missed / wrong (see OUTCOME).
  arms: nominal, broad, oracle, method (the routed policy; G = d127_guard composite). Per arm and unit: walking falls (active_falls),
    stand-interval falls (total - active), first return (first_controlled_return, mean of 12 tests), action change, torque, roll-pitch
    rate RMS (protocol quality, mean), speed tracking (displacement / (speed x active seconds), mean).
Writes cells.json and prints one table. Usage: d140_cell.py NAME OFF"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d140_lib as L  # noqa: E402
from d90_lib import Scores  # noqa: E402
from d110_handover import merged  # noqa: E402
from d112_trigger import Series, first  # noqa: E402

LEGSET = (50, 0.85, 1.02)


def evals(name, cap, letter, off):
    out = []
    for u in L.UNITS:
        p = Path("eval") / cap / str(u) / f"{name}_{letter}_s{off}" / "planner_eval.json"
        d = json.loads(p.read_text())
        rows, q = d["rows"], d["protocol"]["quality"]
        assert len(rows) == 12, p
        tr = [r["displacement_m"] / (r["speed"] * r["active_seconds"]) for r in rows if r["active_seconds"] > 0]
        out.append(dict(falls=int(sum(r["active_falls"] for r in rows)), settling=int(sum(r["total_falls"] - r["active_falls"] for r in rows)),
                        ret=float(np.mean([r["first_controlled_return"] for r in rows])),
                        action_change=float(np.mean(q["action_change"])), torque=float(np.mean(q["torque_abs"])),
                        sway=float(np.mean(q["roll_pitch_rate_rms"])), track=float(np.mean(tr)) if tr else 0.0))
    agg = {k: (int(sum(x[k] for x in out)) if k in ("falls", "settling") else float(np.mean([x[k] for x in out]))) for k in out[0]}
    return dict(policy=name, units=out, **agg)


def leg_position(Z, st, names, k):
    """Walking falls, stand-interval falls and walking seconds of the session before the rule-D decision at block k."""
    li, s, t = st[4][k]
    f = w = sf = 0
    for j, n in enumerate(names[:li + 1]):
        for sp in ("s03", "s06"):
            F, W, S = Z.z[f"{n}/{sp}/fall"], Z.z[f"{n}/{sp}/walk"], Z.z[f"{n}/{sp}/setfall"]
            if j < li or (sp == "s03" and s == "s06"):
                f, w, sf = f + int(F[-1]), w + int(W[-1]), sf + int(S[-1])
            elif sp == s:
                f, w, sf = f + int(F[t]), w + int(W[t]), sf + int(S[t])
    return f, sf, w / 50


def outcome(cell, true, route, s):
    if cell == "none":
        return "right" if route == "none" else "wrong"
    if cell.startswith("leg"):
        return "right" if route == "leg:" + cell[3:5] else ("wrong" if route.startswith("leg:") else "missed")
    if cell.startswith("pcap"):
        if route == "cap":
            return "right" if s["A"]["covered"] else "wrong"
        return {"guard": "fallback", "none": "missed"}.get(route, "wrong")
    return {"allens": "right", "guard": "fallback", "none": "missed"}.get(route, "wrong")


def main():
    name, off = sys.argv[1], sys.argv[2]
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    F, Z = Scores("scores.npz"), merged("L.npz")
    SL = Series(Z, "L")
    sess = json.loads(Path("sessions.json").read_text())
    routes = json.loads(Path("method_routes.json").read_text())
    res = dict(cond=name, set=cset, nuisance=nui or "none", letter=letter, cells={})
    print(f"## 조건 {name} ({cset}, {nui or '교란 없음'})")
    print("|칸|경로|결과|판정까지 걷기 (초)|식별 걷기 낙상|정책|방법 시험 낙상|공칭|넓은 범위|오라클|방법 return|오라클 return|")
    print("|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        cap = "%.2f" % L.cap_of(true, kp)
        ident = json.loads(Path(f"identification_{cell}.json").read_text())
        key, s = next(iter(ident.items()))
        leg = sess[f"identification_{cell} · {key}"]
        r = routes[cell]
        first_logs, second_logs, offs = L.names(i, letter, f)
        assert s["ident_logs"] == first_logs
        if leg is not None:
            st = SL.run(first_logs)
            k = first(st, *LEGSET)
            assert k is not None and str(st[3][k]) == leg, (cell, leg)
            wf, sf, ws = leg_position(Z, st, first_logs, k)
            walked = dict(first=first_logs, second=[], offset=[])
        else:
            a = s["A"]
            cap_first = a["cls"] == "cap" or bool(a.get("unconfirmed"))
            need_off = a["cls"] in ("cap", "ALL")
            assert not (need_off and s.get("offset_missing")), cell
            walked = dict(first=first_logs, second=second_logs if cap_first else [], offset=offs if need_off else [])
            fa = F.falls(first_logs, L.TI)
            fb = F.falls(second_logs, L.TI) if cap_first else (0, 0, 0.0)  # D130_DROP06 lists the second set: s03 only
            fc = F.falls(offs, L.TI) if need_off else (0, 0, 0.0)
            wf, sf, ws = fa[0] + fb[0] + fc[0], fa[1] + fb[1] + fc[1], fa[2] + fb[2] + fc[2]
        route = r["route"]
        oc = outcome(cell, true, route, s)
        suf_or = L.oracle(cell, true, kp, "")[0]
        arms = {"nominal": lambda: evals(f"{cell}-{L.NOMINAL[0]}_ens", cap, letter, off), "broad": lambda: evals(f"{cell}-{L.BROAD[0]}_ens", cap, letter, off),
                "oracle": lambda: evals(f"{cell}-{suf_or}", cap, letter, off)}
        arms = {k: v() for k, v in arms.items() if k in L.ARMS}  # design 141: D140_ARMS (default all three)
        arms["method"] = evals(f"{cell}-{r['policy']}", cap, letter, off)
        res["cells"][cell] = dict(
            route=route, policy=r["policy"], outcome=oc, leg=leg, cls_first=s["A"]["cls"], c=s["A"]["c"], lo=s.get("lo"),
            covered=s["A"].get("covered"), ident_falls=int(wf), ident_settling=int(sf), decision_s=float(ws),
            walked={k: len(v) for k, v in walked.items()}, arms=arms, total_method=int(wf) + arms["method"]["falls"])
        g = lambda a, k, fmt: format(arms[a][k], fmt) if a in arms else "–"  # noqa: E731
        print(f"|{cell}|{route}|{oc}|{ws:.0f}|{wf}|{r['policy']}|{arms['method']['falls']}|{g('nominal', 'falls', 'd')}|{g('broad', 'falls', 'd')}|"
              f"{g('oracle', 'falls', 'd')}|{arms['method']['ret']:.2f}|{g('oracle', 'ret', '.2f')}|")
    Path("cells.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
