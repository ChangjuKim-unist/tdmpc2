"""Design 89 report: d88_report.py with the reference P redefined as the true-size SEED ENSEMBLE PREFIX_t_ens3 (action average of
PREFIX_t_p{1,2,3}, true-size U(CAP - 0.02, CAP + 0.02)), because the method's own output is a seed ensemble; the single true-size
students are reported as a secondary table when their tests exist.
- V (feasibility of the size): P's falls over 72 trials <= 5 without nuisance and <= 25 with it.
  Mode "gate" checks V only (the driver stops after the reference when V fails).
- K2 (pass, only meaningful with V): in every session the ensemble PREFIX_k{c}_ens is non-inferior to P in the session's condition
  (noninf: falls <= falls_P + max(5, ceil(0.25 falls_P)); one-sided 95% lower bound of return - P >= -10% of P's return); a session whose first
  log is not read as a cap fault has no student and fails K2.
- K1 (ensemble gain, nuisance sessions): ensemble falls <= the members' mean falls in every nuisance session, and the sum of
  ensemble falls <= 0.6 x the sum of the members' mean falls.
Usage: d86_report.py RUN_ROOT NS CAP PREFIX OUT_DIR [gate]"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d81_report as Q  # noqa: E402


def noninf(x, ref):
    """Design 89 rule: falls <= falls_P + max(5, ceil(0.25 falls_P)) and return non-inferior to P, i.e. the one-sided 95% lower bound
    of return - P (paired over the 6 units, t5 = 2.0150) >= -10% of P's mean first return."""
    p = R.paired(x, ref)
    d = np.array(p["diff"])
    lb = float(d.mean() - 2.0150 * d.std(ddof=1) / math.sqrt(len(d)))
    marg = 0.10 * abs(float(np.mean([r["ret"] for r in ref])))
    fx, ft = R.falls(x), R.falls(ref)
    fm = max(5, math.ceil(0.25 * ft))
    return dict(p, falls=(fx, ft), margin=fm, lb1=lb, ret_margin=marg, ok=bool(fx <= ft + fm and lb >= -marg))


def gate(root, cap, prefix):
    P = {c: R.rows_of(root, cap, f"{prefix}_t_ens3", f"{c}_s0") for c in "n0"}
    fP = {c: float(R.falls(P[c])) for c in "n0"}
    ref = {}
    for c in "n0":
        try:
            ref[c] = [R.rows_of(root, cap, f"{prefix}_t_p{k}", c) for k in (1, 2, 3)]
        except FileNotFoundError:
            ref[c] = None
    return ref, P, fP, bool(fP["0"] <= 5 and fP["n"] <= 25)


def main():
    root, ns, cap, prefix, out = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5])
    only_gate = len(sys.argv) > 6 and sys.argv[6] == "gate"
    out.mkdir(parents=True, exist_ok=True)
    ref, P, fP, V = gate(root, cap, prefix)
    lo, hi = float(cap) - 0.02, float(cap) + 0.02
    G = [f"## V · 기준 P의 보행 가능성 (참 크기 U({lo:.2f}, {hi:.2f}) seed 1–3 앙상블, 실제 상한 {cap})", "",
         "|조건|P(앙상블) 낙상|P 첫 return|한도|구성원 하나씩 낙상 (보조)|", "|---|---:|---:|---:|---|"]
    for c, lim in (("n", 25), ("0", 5)):
        single = " ".join(str(R.falls(x)) for x in ref[c]) if ref[c] else "—"
        G.append(f"|{c}|{fP[c]:.0f}|{np.mean([r['ret'] for r in P[c]]):.2f}|{lim}|{single}|")
    G += ["", f"V · {'만족' if V else '불만족'}"]
    if only_gate:
        (out / "gate.json").write_text(json.dumps(dict(V=V, falls_P=fP), indent=1) + "\n")
        (out / "gate.md").write_text("\n".join(G) + "\n")
        print("\n".join(G))
        print("GATE_PASS" if V else "GATE_FAIL")
        return
    ident = json.loads((root / "identification.json").read_text())
    tc = float(cap)
    L = [f"# 끝까지 확인: 고장 크기 {cap} (설계 89)", ""] + G + ["", "## 식별 (복제 A, 오프셋 보정)", "",
         f"|세션|종류 결정|원래 크기|오프셋|보정 크기 c|오차|재학습 범위|{cap} 포함|", "|---|---|---:|---:|---:|---:|---|---|"]
    for key, s in ident.items():
        a = s["A"]
        rng = f"U({s['lo']:.2f}, {s['hi']:.2f})" if "prefix" in s else "없음"
        cover = "예" if "prefix" in s and s["lo"] - 1e-9 <= tc <= s["hi"] + 1e-9 else "아니오"
        L.append(f"|{key}|{a['decision']}|{a['raw']:.2f}|{a['offset']:+.2f}|{a['corrected']:.2f}|{a['err']:+.2f}|{rng}|{cover}|")
    L += ["", f"## 시험 (실제 상한 {cap}, 세션 조건, 72시험) · seed 앙상블 대 기준 P", "",
          f"|세션|앙상블 낙상|구성원 낙상 (seed 1–{ns}, 교란만)|구성원 평균|P(앙상블) 낙상|앙상블 return − P [95%]|한쪽 95% 하한 (허용)|K2|",
          "|---|---:|---|---:|---:|---:|---:|---|"]
    K2, K1each, ne, nm = True, True, 0.0, 0.0
    res, qual = dict(sessions={}, V=V, falls_P=fP), {}
    for key, s in ident.items():
        if "prefix" not in s:
            K2 = False
            L.append(f"|{key}|학생 없음||||||불만족|")
            continue
        p, cond = s["prefix"], s["cond"]
        e = R.rows_of(root, cap, f"{p}_ens", f"{cond}_s0")
        f = [R.falls(R.rows_of(root, cap, f"{p}_p{k}", cond)) for k in range(1, ns + 1)] if cond == "n" else None
        c = noninf(e, P[cond])
        K2 &= c["ok"]
        mean_f = float(np.mean(f)) if f else None
        if cond == "n":
            ne += R.falls(e)
            nm += mean_f
            K1each &= R.falls(e) <= mean_f
        res["sessions"][key] = dict(c, member_falls=f, mean_falls=mean_f)
        fs, ms = (" ".join(map(str, f)), f"{mean_f:.1f}") if f else ("—", "—")
        qual[(f"{p}_ens", cond)] = e
        L.append(f"|{key}|{R.falls(e)}|{fs}|{ms}|{c['falls'][1]:.0f}|"
                 f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]|{c['lb1']:+.2f} (−{c['ret_margin']:.2f})|"
                 f"{'만족' if c['ok'] else '불만족'}|")
    K1 = bool(K1each and ne <= 0.6 * nm)
    L += ["", f"K2 · {'만족' if K2 else '불만족'}",
          f"K1 · {'만족' if K1 else '불만족'} (교란 세션 앙상블 낙상 합 {ne:g}, 구성원 평균 낙상 합 {nm:.1f}, 비 {ne / max(nm, 1e-9):.2f}; "
          f"세션마다 앙상블 ≤ 평균 {'예' if K1each else '아니오'})", "",
          "## 동작 품질 (72시험)", "",
          "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in "n0":
        L.append(R.quality(f"P(참 크기 앙상블) · {c}", P[c]))
    for (p, c), x in sorted(qual.items()):
        L.append(R.quality(f"{p} · {c}", x))
    passed = bool(V and K2)
    if not V:
        rule = "2 · V 불만족 → 같은 절차를 한 단계 쉬운 크기에서 하는 설계"
    elif K2:
        rule = "1 · 통과 → 사다리 완료(0.43과 이 크기), 사용자 보고"
    elif K1:
        rule = "3 · K2 불만족, K1 만족 → 실패한 범위에 구성원을 늘리는(PPO seed 5–8, 앙상블 8개) 설계"
    else:
        rule = "4 · K1 불만족 → 실패한 범위에서 PPO 480 iteration(D53_ITERS)으로 다시 학습한 seed 1–4 앙상블 설계"
    L[1:1] = ["", f"**종합 판정** · {'통과' if passed else '미통과'} (V {'만족' if V else '불만족'}, K2 {'만족' if K2 else '불만족'}, "
              f"K1 {'만족' if K1 else '불만족'}). 다음 단계 규칙: {rule}.", ""]
    res.update(passed=passed, K1=K1, K2=K2, rule=rule, nuisance_ens=ne, nuisance_mean=nm, ns=ns)
    (out / "paired.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
