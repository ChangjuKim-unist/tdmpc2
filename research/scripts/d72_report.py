"""Design 72 report.
S: sequential joint-residual identification on 24 fresh short logs (identification.json from d72_identify.py), judged by
   S1 (fault-free -> none), S2 (class), S3 (size: cap <= 0.35, leg K_p <= 0.25), S4 (no undecided log, median ticks to
   decision <= 300). Secondary: the design-71 fixed rule on every scored tick (30 s), falls before the decision.
L: leg fault with the joint-residual CUSUM guard (arms d72_*), judged as design 69/70 for the leg (A, B, G).
Next-step rule as registered. Usage: d72_report.py --run RUN_COPY --calib CALIB --leg D62_COPY --leg54 D54_COPY OUT_DIR"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d49_report  # noqa: E402
import d53_report  # noqa: E402
import d70_report as R  # noqa: E402
import d71_identify as I  # noqa: E402
import d71_pilot as D  # noqa: E402
from d71_report import KIND, judge  # noqa: E402

LEG_LOGS = (36, 37, 38, 39, 40, 41)
NAMES = dict(R.NAMES, d72_irg_n="IRG-관절 (교란)", d72_irg_0="IRG-관절 (교란 없음)")


def part_s(run, calib):
    ident = json.loads((run / "identification.json").read_text())
    W, S = D.fit_applied(I.calibration(calib))
    H = D.hypotheses()
    res = {}
    for name, r in sorted(ident.items()):
        kind, cond = name.split("_")[0], name.split("_")[1]
        recs = [I.load(run / "logs" / name / s) for s in ("s03", "s06") if (run / "logs" / name / s / "observations.npz").exists()]
        full = I.identify(W, S, H, recs, None)
        res[name] = dict(kind=kind, cond=cond, seq=r, ok=judge(kind, r["decision"]), full=full, ok_full=judge(kind, full["decision"]))
    free = [v for v in res.values() if v["kind"] == "nominal"]
    fault = [v for v in res.values() if v["kind"] != "nominal"]
    S1 = all(v["ok"][0] for v in free)
    S2 = all(v["ok"][1] for v in fault)
    S3 = all(v["ok"][2] for v in fault)
    ticks = [v["seq"]["ticks"] for v in res.values()]
    median = float(np.median(ticks)) if ticks else float("nan")
    S4 = bool(not any(v["seq"]["undecided"] for v in res.values()) and median <= 300)
    complete = len(res) == 24
    return dict(S1=S1, S2=S2, S3=S3, S4=S4, complete=complete, passed=bool(S1 and S2 and S3 and S4 and complete),
                median_ticks=median, max_ticks=max(ticks) if ticks else None, logs=res,
                full=dict(S1=all(v["ok_full"][0] for v in free), S2=all(v["ok_full"][1] for v in fault),
                          S3=all(v["ok_full"][2] for v in fault)))


def part_l(raw, leg54):
    d53_report.LOGS = LEG_LOGS
    out, L = {}, []
    for cond in ("n", "0"):
        irg = f"d72_irg_{cond}"
        rows = d53_report.rows_of(raw, irg)
        for c in R.COMP[("leg", cond)]:
            rows += d53_report.rows_of(leg54 if (cond == "0" and c != "dr_student") else raw, c)
        falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in {r["arm"] for r in rows}}
        cmp = {}
        for c in R.COMP[("leg", cond)]:
            r = d53_report.paired(irg, c, rows, "first_controlled_return")
            r["falls"] = (falls[irg], falls[c])
            r["passed"] = bool(r["lo"] > 0 and falls[irg] <= falls[c])
            cmp[c] = r
        ok = all(r["passed"] for r in cmp.values())
        out[cond] = dict(comparisons=cmp, passed=ok, falls=falls)
        L += [f"## L{'A · 교란 있음' if cond == 'n' else 'B · 교란 없음'} · FL K_p = 0", "", f"**판정** · {'통과' if ok else '미통과'}", "",
              "IRG-관절 − 비교군, 로그별 첫 자력 보행 return 차이, 95% paired t 구간, 낙상(72시험) IRG / 비교군.", "",
              "|비교군|" + "|".join(f"로그 {l}" for l in LEG_LOGS) + "|평균|95% 구간|낙상|통과|", "|---|" + "---:|" * 9 + "---|"]
        for c, r in cmp.items():
            L.append(f"|{NAMES[c]}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
                     f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")
        L += ["", "### 동작 품질 (72시험)", "", d49_report.HEAD, d49_report.SEP] + \
             [d49_report.arm_row(k, rows) for k in (irg,) + R.COMP[("leg", cond)]] + [""]
    g_n, g_0 = R.guard(raw, "d72_irg_n", LEG_LOGS), R.guard(raw, "d72_irg_0", LEG_LOGS)
    g_rep, g_rep_n = R.guard(raw, "d72_irg_repaired_0", LEG_LOGS), R.guard(raw, "d72_irg_repaired_n", LEG_LOGS)
    det, need = R.on_fallback(g_rep), R.OLD["leg"][2] - 6
    cal = [g["repair_calibration"] for g in g_0]
    delay = [[t for t in g["trip_tick"] if t >= 0] for g in g_rep]
    gd = dict(alarms_n=R.alarms(g_n), alarms_0=R.alarms(g_0), detect=det, need=need, detect_n=R.on_fallback(g_rep_n),
              per_log=dict(alarms_n=[R.alarms([g]) for g in g_n], alarms_0=[R.alarms([g]) for g in g_0],
                           detect=[R.on_fallback([g]) for g in g_rep], detect_n=[R.on_fallback([g]) for g in g_rep_n]),
              calibration=[{k: c.get(k) for k in ("r_fault", "r_free", "drift", "h", "separated")} for c in cal],
              delay_median_ticks=[float(sorted(d)[len(d) // 2]) if d else None for d in delay])
    gd["ok"] = bool(gd["alarms_n"] <= 3 and gd["alarms_0"] <= 3 and det >= need)
    out["guard"] = gd
    L += ["## LG · 회복 감지 · FL K_p = 0", "", f"**판정** · {'통과' if gd['ok'] else '미통과'}", "", "|항목|값|기준|", "|---|---:|---|",
          f"|오경보, 교란 있음 (실제 고장 72시험)|{gd['alarms_n']}|≤ 3|", f"|오경보, 교란 없음 (실제 고장 72시험)|{gd['alarms_0']}|≤ 3|",
          f"|고장 없음에서 fallback으로 (72시험)|{det}|≥ {need}|", f"|보조 · 고장 없음 + 교란에서 fallback으로 (72시험)|{gd['detect_n']}|판정 밖|", "",
          f"로그별 · 교란 오경보 {gd['per_log']['alarms_n']} · 교란 없음 오경보 {gd['per_log']['alarms_0']} · 고장 없음 감지 {gd['per_log']['detect']} "
          f"· 고장 없음 + 교란 감지 {gd['per_log']['detect_n']}", "",
          "보정 (로그별): " + "; ".join(f"r고장 {c['r_fault']} r정상 {c['r_free']} h {c['h']}" for c in gd["calibration"]), "",
          f"감지 지연 중앙값 (스텝, 로그별): {gd['delay_median_ticks']}", ""]
    src_new, src_old = R.sources(raw, "d72_irg_n", LEG_LOGS), R.sources(raw, "d69_irg_n", LEG_LOGS)
    out["sources"] = dict(new=src_new, old=src_old)
    L += ["### 낙상 출처 · 교란 있음 (시험 수 / 낙상)", "", "|출처|IRG-관절|IRG-clip (설계 69)|", "|---|---:|---:|"] + \
         [f"|{k}|{src_new[k][0]} / {src_new[k][1]}|{src_old[k][0]} / {src_old[k][1]}|" for k in src_new] + [""]
    vs = {}
    for cond in ("0", "n"):
        rows = d53_report.rows_of(raw, f"d72_irg_{cond}") + d53_report.rows_of(raw, f"d69_irg_{cond}")
        vs[cond] = d53_report.paired(f"d72_irg_{cond}", f"d69_irg_{cond}", rows, "first_controlled_return")
    out["vs_d69"] = vs
    L += [f"진단 · IRG-관절 − 설계 69 IRG-clip: 교란 없음 {vs['0']['mean']:+.2f} [{vs['0']['lo']:+.2f}, {vs['0']['hi']:+.2f}], "
          f"교란 있음 {vs['n']['mean']:+.2f} [{vs['n']['lo']:+.2f}, {vs['n']['hi']:+.2f}].", ""]
    out["passed"] = bool(out["n"]["passed"] and out["0"]["passed"] and gd["ok"])
    return out, L


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "calib", "leg", "leg54"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d49_report.NAMES.update(NAMES)
    s = part_s(a.run, a.calib)
    leg, LL = part_l(a.leg, a.leg54)
    passed = bool(s["passed"] and leg["passed"])
    if passed:
        rule = "1 · 종합 통과 → 관절 잔차 식별과 회복 감지(두 고장)를 넣는 논문 수정과 실기 수집 절차를 사용자에게 제안(승인 뒤)"
    elif s["passed"]:
        rule = "2 · S 통과, L 미통과 → 다리는 설계 69 회복 감지 유지, 식별과 토크 회복 감지만 넣는 논문 수정을 사용자에게 제안"
    elif s["complete"] and not s["S1"]:
        rule = "3 · S1 미통과 → 교란 무작위화 고장 없음 기록을 보정에 넣은 관절 모델로 다시 식별(설계 하나)"
    else:
        rule = "4 · 그 밖 → 사용자 보고"
    f = lambda b: "통과" if b else "미통과"  # noqa: E731
    L = ["# Go1 순차 관절 잔차 식별 + 다리 관절 잔차 회복 감지 (설계 72)", "",
         f"**종합 판정** · {f(passed)} (S {f(s['passed'])}: S1 {f(s['S1'])}, S2 {f(s['S2'])}, S3 {f(s['S3'])}, S4 {f(s['S4'])}, 로그 {len(s['logs'])}/24; "
         f"L {f(leg['passed'])}: A {f(leg['n']['passed'])}, B {f(leg['0']['passed'])}, G {f(leg['guard']['ok'])}). 다음 단계 규칙: {rule}.", "",
         "## S · 순차 식별", "", f"판정까지 채점 스텝 중앙값 {s['median_ticks']:.0f} (기준 ≤ 300), 최대 {s['max_ticks']}. 50스텝 = 1초.", "",
         "|로그|조건|참|순차 판정|손실비|판정까지 스텝 (속도)|결정 전 넘어짐|30초 전체 판정 (보조)|", "|---|---|---|---|---:|---|---:|---|"]
    for name, v in s["logs"].items():
        q = v["seq"]
        mark = lambda ok: "맞음" if all(ok) else "틀림"  # noqa: E731
        L.append(f"|{name}|{'교란' if v['cond'] == 'n' else '없음'}|{KIND[v['kind']]}|{q['decision']} ({mark(v['ok'])}){' 미결정' if q['undecided'] else ''}|"
                 f"{q['ratio']:.3f}|{q['ticks']} ({q['speed']})|{q['falls']}|{v['full']['decision']} ({mark(v['ok_full'])})|")
    L += ["", f"보조(30초 전체, 설계 71 규칙) · S1 {s['full']['S1']}, S2 {s['full']['S2']}, S3 {s['full']['S3']}.", ""]
    for kind in KIND:
        for cond in ("n", "0"):
            vs = [v for v in s["logs"].values() if v["kind"] == kind and v["cond"] == cond]
            if vs:
                L.append(f"- {KIND[kind]} · {'교란' if cond == 'n' else '교란 없음'}: 결정 전 넘어짐 {[v['seq']['falls'] for v in vs]}, "
                         f"판정까지 스텝 {[v['seq']['ticks'] for v in vs]}")
    L += [""] + LL
    res = dict(passed=passed, rule=rule, S=s, L=leg)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (a.out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
