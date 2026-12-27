"""Design 134 (registered): the integrated decision of one session = the leg decision first, then the cap line.
  1. Leg decision (design 133): model L scores (d112_extract.py), rule D with D134_LEG_SET="T a m", cumulative over the session's
     first-set logs in order (s03 then s06 of each log, whole slots, d112_trigger.Series/first). If it fires the session goes to
     that leg's teacher (route "leg:XX"); the cap line is not run.
  2. Otherwise the cap line of design 132 on the F_V scores (d114_extract.py, replicate A): first-set class with the per-log vote
     (D132_VOTE), walk cut D108_SETTING (ACCEPT MARGIN MIN_NONE SECONDS, the d119_stage_a fast rule); a first-set "cap" is kept only
     if the second set, decided from its s03 slots only (design 130), also says "cap" (route "cap"; the read size then picks the
     range ensemble or G, see d127_route.py); ALL, a leg class or an unconfirmed cap -> "guard" (G); "none" -> nominal.
Sets: per group (log-name prefix, condition) M random 6-log first sets (rng 134) with a disjoint second set from the rest of the
group (rng 1342), as d119_stage_a.py. Criteria (limits in the design-134 document):
  C   fault-free groups (none): final route other than "none" <= 1 % per condition (leg fired or cap line not none);
  L3  fault-free and cap groups (none, pcapXX, and other non-leg groups): leg fired <= 1 % per group and condition;
  A   leg groups (legXX0): right-leg route >= 95 % and route "cap" <= 1 % per leg and condition.
Sessions: every identification_*.json given (d117_identify.py output, key "ident_logs"): the leg decision on the session's first
set; prints one line per session and "SESSIONS fired K of N" (K2F needs K = 0 for cap sessions); D134_SESSIONS_OUT = path of a
json {"FILESTEM · SESSION": decided leg or null} (read by d134_k2a.py).
Recorded: route shares per group, per-log walking and stand-interval (settling) falls per group (the stand-interval falls are the
falls in the zero-action holds after every reset, outside S).
Design 138: D138_PROBE="ta tr" with D138_FEATS=FEATS.json[,...] (d138_probe.py features) replaces the leg decision by the stand
probe of the set's (session's) first log (default off = design 134). D134_LEG_SET is then not read.
Design 139: D139_PROBE="ta tr" with D138_FEATS and D139_REFS (d139_probe.py: the stand probe against the site's fault-free
reference pose) decides first on the set's first log; if it does not fire, rule D (D134_LEG_SET, model L) decides as design 134
(default off).
Usage (simdist image): D108_SETTING=... D132_VOTE=3 D130_CONFIRM_S03=1 D134_LEG_SET="50 0.85 1.02" \
    d134_integrate.py FV.npz[,FV2.npz] L.npz[,L2.npz] [identification_X.json ...]"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d90_lib as L  # noqa: E402
from d102_dev import Steps  # noqa: E402
from d110_handover import merged  # noqa: E402
from d112_trigger import Series, first  # noqa: E402

a_, m_, n_, t_ = os.environ["D108_SETTING"].split()
SETTING, TI = (float(a_), float(m_), int(n_)), int(t_)
CONF = ("s03",) if os.environ.get("D130_CONFIRM_S03", "") == "1" else ("s03", "s06")
PROBE = os.environ.get("D138_PROBE", "")  # design 138
if PROBE:
    import d138_probe as P  # noqa: E402
    PA, PR = (float(x) for x in PROBE.split())
    FEATS = P.load(os.environ["D138_FEATS"])
    LEGSET = ("probe", PA, PR)
else:
    LT, LA, LM = os.environ["D134_LEG_SET"].split()
    LEGSET = (int(LT), float(LA), float(LM))
PROBE2 = os.environ.get("D139_PROBE", "")  # design 139
if PROBE2:
    assert not PROBE
    import d139_probe as P2  # noqa: E402
    QA, QR = (float(x) for x in PROBE2.split())
    FEATS2, REFS2 = P2.P1.load(os.environ["D138_FEATS"]), P2.refs()
M = int(os.environ.get("D134_SETS", "") or 2000)
LIMIT, RIGHT = 0.01, 0.95


def main():
    F, Z = merged(sys.argv[1]), merged(sys.argv[2])
    SF, SL = Steps(F), Series(Z, "L")
    single = {}

    def sdec(names, setting, slots=("s03", "s06")):
        """Steps.decide; logs with no scored rows decide "none", as d90_lib.Scores.decide (execution fix: re-stand logs can have
        no walking row within the cut)."""
        st = SF.run(names, TI, slots)
        return SF.decide(st, *setting) if len(st[3]) else "none"

    def capline(L6, S6):
        d = sdec(L6, SETTING)
        if L.VOTE and d != "none":
            k = 0
            for n in L6:
                if n not in single:
                    single[n] = sdec([n], SETTING)
                k += single[n] != "none"
            if k < L.VOTE:
                d = "none"
        if d == "none":
            return "none"
        if d == "cap":
            return "cap" if sdec(S6, SETTING, CONF) == "cap" else "guard"
        return "guard"

    def legdec(L6):
        if PROBE:  # design 138: the stand probe of the first log, decided before its walk
            g = P.decide(FEATS[L6[0]], PA, PR)
            return None if g is None else (g, (0, "s03", FEATS[L6[0]]["n"]))
        if PROBE2:  # design 139: the reference-pose stand probe of the first log, then rule D
            g = P2.decide(FEATS2[L6[0]], REFS2[P2.cond_of(L6[0])], QA, QR)
            if g is not None:
                return (g, (0, "s03", FEATS2[L6[0]]["n"]))
        st = SL.run(L6)
        k = first(st, *LEGSET)
        return None if k is None else (str(st[3][k]), st[4][k])

    rng = np.random.default_rng(7)  # the d119_stage_a check of the fast rule against d90_lib (vote included)
    agree = 0
    for _ in range(200):
        L6 = list(rng.choice(F.logs, 6, replace=False))
        base = (L.ACCEPT, L.MARGIN, L.MIN_NONE)  # d90_lib's own thresholds, as the d119_stage_a check
        d = sdec(L6, base)
        if L.VOTE and d != "none" and sum(sdec([n], base) != "none" for n in L6) < L.VOTE:
            d = "none"
        agree += d == F.decide_first(L6, TI, "A")[0]
    print(f"check: fast rule equals d90_lib decide_first in {agree} of 200 random sets")
    assert agree == 200

    groups = {}
    for n in F.logs:
        groups.setdefault((n.split("_")[0], n.split("_")[1]), []).append(n)
    missing = [n for v in groups.values() for n in v if n not in Z.logs]
    assert not missing, f"logs without model-L scores: {missing[:5]} ({len(missing)})"
    print((f"\nleg decision stand probe ta {PA} · tr {PR} (design 138)" if PROBE else
           (f"\nleg decision reference-pose stand probe ta {QA} · tr {QR}, then " if PROBE2 else "\nleg decision ") +
           f"T {LEGSET[0]} · a {LEGSET[1]} · m {LEGSET[2]} (model L)") + f"; cap line ACCEPT {SETTING[0]} · MARGIN {SETTING[1]}, "
          f"walk {TI} s per slot, vote {L.VOTE}, second set slots {' '.join(CONF)}; random 6-log sets {M}")

    print("\n|무리 · 조건|로그|로그당 걷기 낙상|로그당 정지 구간 낙상|로그당 걷는 시간 (초)|")
    print("|---|---:|---:|---:|---:|")
    for k in sorted(groups):
        fl = [F.falls([n], TI) for n in groups[k]]
        print(f"|{k[0]} · {k[1]}|{len(fl)}|{np.mean([x[0] for x in fl]):.2f}|{np.mean([x[1] for x in fl]):.2f}|{np.mean([x[2] for x in fl]):.0f}|")

    rng, rng2 = np.random.default_rng(134), np.random.default_rng(1342)
    routes = {}
    for k in sorted(groups):
        v = sorted(groups[k])
        if len(v) < 12:
            print(f"skip {k}: {len(v)} logs (< 12)")
            continue
        r = []
        for _ in range(M):
            L6 = list(rng.choice(v, 6, replace=False))
            S6 = list(rng2.choice([n for n in v if n not in L6], 6, replace=False))
            g = legdec(L6)
            r.append(f"leg:{g[0]}" if g else capline(L6, S6))
        routes[k] = np.array(r)

    print("\n|무리 · 조건|경로 none|경로 cap|경로 guard (G)|경로 다리 선생 (맞는 다리 · 틀린 다리)|")
    print("|---|---:|---:|---:|---:|")
    for k, r in routes.items():
        leg = np.char.startswith(r.astype(str), "leg:")
        right = r == f"leg:{k[0][3:5]}" if k[0].startswith("leg") else np.zeros(len(r), bool)
        print(f"|{k[0]} · {k[1]}|{np.mean(r == 'none'):.1%}|{np.mean(r == 'cap'):.1%}|{np.mean(r == 'guard'):.1%}|"
              f"{np.mean(leg):.1%} ({np.mean(right):.1%} · {np.mean(leg & ~right):.1%})|")

    c_val, l3_val, a_val = {}, {}, {}
    for k, r in routes.items():
        leg = np.char.startswith(r.astype(str), "leg:")
        if k[0] == "none":
            c_val[k] = float(np.mean(r != "none"))
        if k[0].startswith("leg"):
            a_val[k] = (float(np.mean(r == f"leg:{k[0][3:5]}")), float(np.mean(r == "cap")))
        else:
            l3_val[k] = float(np.mean(leg))
    if c_val:
        ok = max(c_val.values()) <= LIMIT
        print(f"\nC {'met' if ok else 'not met'} (고장 없음 묶음이 none 밖으로: "
              + ", ".join(f"{k[1]} {v:.1%}" for k, v in sorted(c_val.items())) + ", 한도 1%)")
    if l3_val:
        ok = max(l3_val.values()) <= LIMIT
        print(f"L3 {'met' if ok else 'not met'} (다리가 아닌 묶음의 다리 판정: "
              + ", ".join(f"{k[0]}·{k[1]} {v:.1%}" for k, v in sorted(l3_val.items())) + ", 한도 1%)")
    if a_val:
        ok = all(x >= RIGHT and y <= LIMIT for x, y in a_val.values())
        print(f"A {'met' if ok else 'not met'} (다리 묶음 맞는 다리 · cap 경로: "
              + ", ".join(f"{k[0][3:5]}·{k[1]} {x:.1%} · {y:.1%}" for k, (x, y) in sorted(a_val.items())) + ", 한도 95% 이상 · 1% 이하)")

    sess = [(p, key, s) for p in sys.argv[3:] for key, s in json.loads(Path(p).read_text()).items() if "ident_logs" in s]
    if sess:
        print("\n|파일 · 세션|조건|다리 판정 (첫 묶음)|")
        print("|---|---|---|")
        fired, out = 0, {}
        for p, key, s in sess:
            g = legdec(s["ident_logs"])
            fired += g is not None
            out[f"{Path(p).stem} · {key}"] = g[0] if g else None
            where = f"{g[0]} (로그 {g[1][0] + 1}, {g[1][1]}, 틱 {g[1][2]})" if g else "없음"
            print(f"|{Path(p).stem} · {key}|{s['cond']}|{where}|")
        print(f"\nSESSIONS fired {fired} of {len(sess)}")
        if os.environ.get("D134_SESSIONS_OUT"):
            Path(os.environ["D134_SESSIONS_OUT"]).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
