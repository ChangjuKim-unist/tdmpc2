"""Design 144 (registered): two-walker identification on a design-140-form condition root (local RTX 3060; simdist image, run in
the condition root with D132_VOTE=3, D130_DROP06=/run/drop06.txt, D136_ALL_ENS=1, D140_SEED_BASE=250000).
Arms per session (one session per fault cell, design-140 names and seeds):
  frozen F: the design-140 identification walked by R (d95_k028): leg line (rule D T 50 a 0.85 m 1.02, model L), first-set class with
     the vote, second set if cap, offset walk if cap or ALL, route d127/d136 (leg:X, none, cap, guard, allens).
  two-walker TW: R walks first-set logs in order. The switch log k is the first of logs 1..KMAX (KMAX = 3, so that W walks at least
     the 3 logs a vote needs) whose single-log class (Scores.decide, replicate A, frozen class setting 0.997 / 1.05 / 1e9) is ALL,
     provided the leg line has not decided in logs 1..k. On a switch W (d143_ka) walks first-set logs k+1..6 (same names and seeds,
     root logs_w) and they are scored with the F_V model fitted on W's calibration walks (fcal_w -> scores_w.npz). W class =
     decide_first over those logs (vote 3). W class ALL: W walks the six offset logs (known cap 0.36, root logs_w); size
     c_W = round(read(W first logs) - round(read(W offset logs) - 0.36, 2), 2) (lb read, tau 0.002, replicate A); route allens if
     c_W > 0.30, else guard (the design-136 ALL rule). W class not ALL: back to the frozen path (R walks the frozen session; the W
     logs' falls are added). No switch: TW = F.
Identification-walk falls (as d140_cell): walking falls of the logs the arm walks (leg session: before the rule-D decision; second set
s03 only); stand-interval falls and walking seconds apart.
Modes:
  trigger NAME   after phase 1: trigger.json, prints the W first-set jobs ("logs_w 1 JOB").
  woffs NAME     after the W first-set logs are scored: wclass.json, prints the W offset jobs.
  report NAME    after everything: checks (W logs: registered set, finished, truth, re-stand, PhysX), tw.json, tables.
  verdict ROOT   pools ROOT/c_0 and ROOT/c_n (design 145: D144_CONDS = condition names, default "0 n"; D144_TITLE = report title): criteria
     T1 (target): ALL-family (pall35, pall50, pall75) identification walking falls, TW <= 0.5 x F (F > 0).
     T2 (outcomes): in no session is the TW outcome rank below F's (right 2 > fallback 1 > missed = wrong 0).
     T3 (elsewhere): non-ALL identification walking falls, TW <= F + max(2, ceil(0.25 F))."""
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d140_lib as L  # noqa: E402
import d90_lib  # noqa: E402
from d90_lib import Scores  # noqa: E402

d90_lib.ACCEPT, d90_lib.MARGIN, d90_lib.MIN_NONE = 0.997, 1.05, 1000000000  # frozen class setting (D102_CLASS)
TAU, KMAX = 0.002, 3
W = "d143_ka_p1,d143_ka_p2,d143_ka_p3,d143_ka_p4"
LEGSET = (50, 0.85, 1.02)
RANK = {"right": 2, "fallback": 1, "missed": 0, "wrong": 0}
PHYSX = re.compile("fail to launch|Cuda context manager error")


def read(Z, names, rep="A", tau=TAU):
    """d141_early.read (the design-132 lb read)."""
    Jm = sum(Z.z[f"{n}/{s}/{rep}/fine"][Z.ticks(n, s, L.TI)].sum(0) for n in names for s in ("s03", "s06"))
    return float(Z.caps[int(np.nonzero(Jm <= Jm.min() * (1 + tau))[0][0])])


def sessions(i, letter, path):
    sess = json.loads(Path(path).read_text(encoding="utf-8"))
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        ident = json.loads(Path(f"identification_{cell}.json").read_text())
        key, s = next(iter(ident.items()))
        first, second, offs = L.names(i, letter, f)
        assert s["ident_logs"] == first, cell
        yield f, cell, true, kp, s, sess[f"identification_{cell} · {key}"], first, second, offs


def leg_block(SL, first, leg):
    from d112_trigger import first as first_block
    st = SL.run(first)
    k = first_block(st, *LEGSET)
    assert k is not None and str(st[3][k]) == leg, leg
    return st, k


def job(root, n, alpha, kp, letter):
    return f"{root} 1 " + L.log_job(n, alpha, kp, letter, W)


def trigger(name):
    from d110_handover import merged
    from d112_trigger import Series
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    F, SL = Scores("scores.npz"), Series(merged("L.npz"), "L")
    out, jobs = {}, []
    for f, cell, true, kp, s, leg, first, second, offs in sessions(i, letter, "sessions1.json"):
        li = None
        if leg is not None:
            st, kb = leg_block(SL, first, leg)
            li = st[4][kb][0]  # 0-based log of the rule-D decision
        votes = [F.decide([x], L.TI, "A")[0] for x in first[:KMAX]]
        k = None
        for j in range(1, KMAX + 1):
            if li is not None and li <= j - 1:  # the leg line decided during log j or before
                break
            if votes[j - 1] == "ALL":
                k = j
                break
        out[cell] = dict(k=k, leg=leg, leg_log=None if li is None else li + 1, votes=votes)
        if k:
            jobs += [job("logs_w", n, L.cap_of(true, kp), kp, letter) for n in first[k:]]
    Path("trigger.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(jobs))


def woffs(name):
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    trig = json.loads(Path("trigger.json").read_text())
    Zw = Scores("scores_w.npz") if Path("scores_w.npz").is_file() else None
    out, jobs = {}, []
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        k = trig[cell]["k"]
        if not k:
            continue
        first, second, offs = L.names(i, letter, f)
        c = Zw.decide_first(first[k:], L.TI, "A")[0]
        out[cell] = c
        if c == "ALL":
            jobs += [job("logs_w", n, L.KNOWN, kp, letter) for n in offs]
    Path("wclass.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(jobs))


def falls3(Z, names):
    return np.array(Z.falls(names, L.TI), dtype=float) if names else np.zeros(3)


def report(name):
    os.environ.setdefault("D136_ALL_ENS", "1")
    from d110_handover import merged
    from d112_trigger import Series
    from d127_route import route
    from d140_cell import leg_position, outcome
    assert os.environ.get("D136_ALL_ENS") == "1"
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    F, Zl = Scores("scores.npz"), merged("L.npz")
    SL = Series(Zl, "L")
    trig = json.loads(Path("trigger.json").read_text())
    wcls = json.loads(Path("wclass.json").read_text()) if Path("wclass.json").is_file() else {}
    Zw = Scores("scores_w.npz") if Path("scores_w.npz").is_file() else None
    # ---- checks of the W logs ----
    bad, expect = [], {}
    for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
        k = trig[cell]["k"]
        if k:
            first, second, offs = L.names(i, letter, f)
            for n in first[k:]:
                expect[n] = (L.cap_of(true, kp), L.kp_arg(kp))
            if wcls.get(cell) == "ALL":
                for n in offs:
                    expect[n] = (L.KNOWN, L.kp_arg(kp))
    got = {d.name for d in Path("logs_w").iterdir()} if Path("logs_w").is_dir() else set()
    if got != set(expect):
        bad.append(f"W logs differ from the registered set: extra {sorted(got - set(expect))}, missing {sorted(set(expect) - got)}")
    for n, (cap, kp) in sorted(expect.items()):
        d = Path("logs_w") / n
        if not (d / "finished.txt").is_file():
            bad.append(f"W log {n} not finished")
            continue
        t = (d / "truth.txt").read_text().split()
        if not (abs(float(t[0]) - cap) < 1e-9 and t[1] == kp and t[2] == (nui or "none") and t[3] == n.split("_")[-1] and t[4] == str(L.TI)
                and t[5].startswith(W + "/") and "vary" in t and t[-1] == "restand"):
            bad.append(f"W log truth {n}: {' '.join(t)}")
        for sp in ("s03", "s06"):
            if PHYSX.search((d / sp / "run.log").read_text(errors="replace")):
                bad.append(f"PhysX GPU error in W log {n}/{sp}")
        if Zw is None or f"{n}/s03/tick" not in Zw.z:
            bad.append(f"W log {n} not scored")
    if bad:
        print("CHECK FAIL"); print("\n".join("  " + b for b in bad)); sys.exit(1)
    print(f"CHECK ok: {len(expect)} W logs (registered set, finished, truth, re-stand, no PhysX error, scored)\n")
    # ---- arms ----
    rows = {}
    for f, cell, true, kp, s, leg, first, second, offs in sessions(i, letter, "sessions.json"):
        if leg is not None:
            st, kb = leg_block(SL, first, leg)
            fz = np.array(leg_position(Zl, st, first, kb), dtype=float)
            rf, cf = "leg:" + leg, None
        else:
            a = s["A"]
            cap_first = a["cls"] == "cap" or bool(a.get("unconfirmed"))
            need_off = a["cls"] in ("cap", "ALL")
            assert not (need_off and s.get("offset_missing")), cell
            fz = falls3(F, first) + (falls3(F, second) if cap_first else 0) + (falls3(F, offs) if need_off else 0)
            rf, cf = route(s), a["c"]
        of = outcome(cell, true, rf, s)
        k, wc = trig[cell]["k"], wcls.get(cell)
        if not k:
            ft, rt, ct, ot = fz, rf, cf, of
        elif wc == "ALL":
            ct = round(read(Zw, first[k:]) - round(read(Zw, offs) - L.KNOWN, 2), 2)
            rt = "allens" if ct > 0.30 + 1e-9 else "guard"
            ft = falls3(F, first[:k]) + falls3(Zw, first[k:]) + falls3(Zw, offs)
            ot = outcome(cell, true, rt, {"A": {"cls": "ALL", "c": ct}})
        else:
            ft, rt, ct, ot = fz + falls3(Zw, first[k:]), rf, cf, of
        rows[cell] = dict(true=true, kp=kp, leg=leg, k=k, votes=trig[cell]["votes"], leg_log=trig[cell]["leg_log"], wcls=wc,
                          F=dict(route=rf, outcome=of, c=cf, falls=int(fz[0]), settling=int(fz[1]), walk_s=float(fz[2])),
                          TW=dict(route=rt, outcome=ot, c=ct, falls=int(ft[0]), settling=int(ft[1]), walk_s=float(ft[2])))
    Path("tw.json").write_text(json.dumps(dict(cond=name, nuisance=nui or "none", rows=rows), indent=1) + "\n")
    print(f"## 조건 {name} ({nui or '교란 없음'}) · 세션별 (F = 얼린 방법, R만 걷기; TW = 두 걷기 정책)")
    print("|칸|R 로그 1-3 단일 종류|다리 판정 로그|전환 k|W 종류|F 경로 · 결과|TW 경로 · 결과|F c|TW c|F 식별 걷기 낙상|TW 식별 걷기 낙상|F 정지 구간 낙상|TW 정지 구간 낙상|")
    print("|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|")
    fmt = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
    for cell, r in rows.items():
        print(f"|{cell}|{' '.join(r['votes'])}|{r['leg_log'] or '–'}|{r['k'] or '–'}|{r['wcls'] or '–'}|{r['F']['route']} · {r['F']['outcome']}|"
              f"{r['TW']['route']} · {r['TW']['outcome']}|{fmt(r['F']['c'])}|{fmt(r['TW']['c'])}|{r['F']['falls']}|{r['TW']['falls']}|"
              f"{r['F']['settling']}|{r['TW']['settling']}|")


def verdict(root):
    rows = []
    for c in os.environ.get("D144_CONDS", "0 n").split():  # design 145
        d = json.loads((Path(root) / f"c_{c}" / "tw.json").read_text())
        rows += [dict(cond=c, cell=k, **v) for k, v in d["rows"].items()]
    allf = [r for r in rows if r["cell"].startswith("pall")]
    rest = [r for r in rows if not r["cell"].startswith("pall")]
    s = lambda rs, a, k: sum(r[a][k] for r in rs)  # noqa: E731
    fA, tA, fO, tO = s(allf, "F", "falls"), s(allf, "TW", "falls"), s(rest, "F", "falls"), s(rest, "TW", "falls")
    worse = [f"{r['cell']}·{r['cond']} ({r['F']['outcome']} -> {r['TW']['outcome']})" for r in rows
             if RANK[r["TW"]["outcome"]] < RANK[r["F"]["outcome"]]]
    t1 = fA > 0 and tA <= 0.5 * fA
    t2 = not worse
    lim = fO + max(2, math.ceil(0.25 * fO))
    t3 = tO <= lim
    print(os.environ.get("D144_TITLE", "# 설계 144 · 두 걷기 정책 식별 (R = d95_k028 먼저, ALL 표가 나오면 W = d143_ka), 개발 교란 0 · n, 로컬") + "\n")
    print("## 고장 무리별 식별 걷기 낙상 (세션 합)")
    print("|무리|세션|F 걷기 낙상|TW 걷기 낙상|F 정지 구간 낙상|TW 정지 구간 낙상|F 판정까지 걷기 (초)|TW 판정까지 걷기 (초)|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    fams = (("고장 없음", "none"), ("상한", "pcap"), ("다리 K_p 0", "leg"), ("ALL K_p", "pall"))
    for lab, p in fams:
        rs = [r for r in rows if r["cell"].startswith(p)]
        print(f"|{lab}|{len(rs)}|{s(rs, 'F', 'falls')}|{s(rs, 'TW', 'falls')}|{s(rs, 'F', 'settling')}|{s(rs, 'TW', 'settling')}|"
              f"{s(rs, 'F', 'walk_s'):.0f}|{s(rs, 'TW', 'walk_s'):.0f}|")
    print("\n## 전환된 세션")
    print("|칸 · 조건|전환 k|W 종류|F 경로 · 결과|TW 경로 · 결과|F c|TW c|F 낙상|TW 낙상|")
    print("|---|---:|---|---|---|---:|---:|---:|---:|")
    fmt = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
    for r in rows:
        if r["k"]:
            print(f"|{r['cell']} · {r['cond']}|{r['k']}|{r['wcls']}|{r['F']['route']} · {r['F']['outcome']}|{r['TW']['route']} · "
                  f"{r['TW']['outcome']}|{fmt(r['F']['c'])}|{fmt(r['TW']['c'])}|{r['F']['falls']}|{r['TW']['falls']}|")
    print(f"\nT1 {'met' if t1 else 'not met'}: ALL 무리 식별 걷기 낙상 TW {tA} 대 F {fA} (허용 {0.5 * fA:.1f})")
    print(f"T2 {'met' if t2 else 'not met'}: 결과가 나빠진 세션 {len(worse)}개" + (f" ({', '.join(worse)})" if worse else ""))
    print(f"T3 {'met' if t3 else 'not met'}: ALL이 아닌 세션 식별 걷기 낙상 TW {tO} 대 F {fO} (허용 {lim})")
    print(f"\nVERDICT T1 {'met' if t1 else 'not met'} · T2 {'met' if t2 else 'not met'} · T3 {'met' if t3 else 'not met'}"
          f" -> {'PASS' if t1 and t2 and t3 else 'FAIL'}")


if __name__ == "__main__":
    mode, arg = sys.argv[1], sys.argv[2]
    if mode != "verdict":
        assert d90_lib.VOTE == 3, "D132_VOTE=3 needed"
    {"trigger": trigger, "woffs": woffs, "report": report, "verdict": verdict}[mode](arg)
