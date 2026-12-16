"""Design 87 report (copy of d86_report.py with its title): Design 86 report: d85_report.py generalised to the true cap CAP and prefix PREFIX, plus the feasibility gate V.
Reference P = per-trial mean of PREFIX_t_p{1,2,3} (true-size U(CAP - 0.02, CAP + 0.02), PPO seeds 1-3, students alone).
- V (feasibility of the size): P's falls (sum over 72 trials of the per-trial mean) <= 5 without nuisance and <= 25 with it.
  Mode "gate" checks V only (the driver stops after the reference when V fails).
- K2 (pass, only meaningful with V): in every session the ensemble PREFIX_k{c}_ens satisfies the design-79 rule against P in the
  session's condition (falls <= falls_P + max(5, ceil(0.25 falls_P)), 95% upper bound of return - P >= 0); a session whose first
  log is not read as a cap fault has no student and fails K2.
- K1 (ensemble gain, nuisance sessions): ensemble falls <= the members' mean falls in every nuisance session, and the sum of
  ensemble falls <= 0.6 x the sum of the members' mean falls.
Usage: d86_report.py RUN_ROOT NS CAP PREFIX OUT_DIR [gate]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d81_report as Q  # noqa: E402


def gate(root, cap, prefix):
    ref = {c: [R.rows_of(root, cap, f"{prefix}_t_p{k}", c) for k in (1, 2, 3)] for c in "n0"}
    P = {c: Q.pooled(*ref[c]) for c in "n0"}
    fP = {c: float(sum(r["falls"] for r in P[c])) for c in "n0"}
    return ref, P, fP, bool(fP["0"] <= 5 and fP["n"] <= 25)


def main():
    root, ns, cap, prefix, out = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5])
    only_gate = len(sys.argv) > 6 and sys.argv[6] == "gate"
    out.mkdir(parents=True, exist_ok=True)
    ref, P, fP, V = gate(root, cap, prefix)
    lo, hi = float(cap) - 0.02, float(cap) + 0.02
    G = [f"## V · 기준 P의 보행 가능성 (참 크기 U({lo:.2f}, {hi:.2f}), PPO seed 1–3, 학생만, 실제 상한 {cap})", "",
         "|조건|seed 1 낙상|seed 2 낙상|seed 3 낙상|P 낙상|P 첫 return|한도|", "|---|---:|---:|---:|---:|---:|---:|"]
    for c, lim in (("n", 25), ("0", 5)):
        G.append(f"|{c}|{'|'.join(str(R.falls(x)) for x in ref[c])}|{fP[c]:.1f}|{np.mean([r['ret'] for r in P[c]]):.2f}|{lim}|")
    G += ["", f"V · {'만족' if V else '불만족'}"]
    if only_gate:
        (out / "gate.json").write_text(json.dumps(dict(V=V, falls_P=fP), indent=1) + "\n")
        (out / "gate.md").write_text("\n".join(G) + "\n")
        print("\n".join(G))
        print("GATE_PASS" if V else "GATE_FAIL")
        return
    ident = json.loads((root / "identification.json").read_text())
    tc = float(cap)
    L = [f"# 끝까지 확인: 고장 크기 {cap} (설계 87)", ""] + G + ["", "## 식별 (복제 A, 오프셋 보정)", "",
         f"|세션|종류 결정|원래 크기|오프셋|보정 크기 c|오차|재학습 범위|{cap} 포함|", "|---|---|---:|---:|---:|---:|---|---|"]
    for key, s in ident.items():
        a = s["A"]
        rng = f"U({s['lo']:.2f}, {s['hi']:.2f})" if "prefix" in s else "없음"
        cover = "예" if "prefix" in s and s["lo"] - 1e-9 <= tc <= s["hi"] + 1e-9 else "아니오"
        L.append(f"|{key}|{a['decision']}|{a['raw']:.2f}|{a['offset']:+.2f}|{a['corrected']:.2f}|{a['err']:+.2f}|{rng}|{cover}|")
    L += ["", f"## 시험 (실제 상한 {cap}, 세션 조건, 72시험) · seed 앙상블 대 기준 P", "",
          f"|세션|앙상블 낙상|구성원 낙상 (seed 1–{ns})|구성원 평균|P 낙상|앙상블 return − P [95%]|K2|",
          "|---|---:|---|---:|---:|---:|---|"]
    K2, K1each, ne, nm = True, True, 0.0, 0.0
    res, qual = dict(sessions={}, V=V, falls_P=fP), {}
    for key, s in ident.items():
        if "prefix" not in s:
            K2 = False
            L.append(f"|{key}|학생 없음|||||불만족|")
            continue
        p, cond = s["prefix"], s["cond"]
        e = R.rows_of(root, cap, f"{p}_ens", f"{cond}_s0")
        f = [R.falls(R.rows_of(root, cap, f"{p}_p{k}", cond)) for k in range(1, ns + 1)]
        c = Q.like(e, P[cond])
        K2 &= c["ok"]
        mean_f = float(np.mean(f))
        if cond == "n":
            ne += R.falls(e)
            nm += mean_f
            K1each &= R.falls(e) <= mean_f
        res["sessions"][key] = dict(c, member_falls=f, mean_falls=mean_f)
        qual[(f"{p}_ens", cond)] = e
        L.append(f"|{key}|{R.falls(e)}|{' '.join(map(str, f))}|{mean_f:.1f}|{c['falls'][1]:.1f}|"
                 f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]|{'만족' if c['ok'] else '불만족'}|")
    K1 = bool(K1each and ne <= 0.6 * nm)
    L += ["", f"K2 · {'만족' if K2 else '불만족'}",
          f"K1 · {'만족' if K1 else '불만족'} (교란 세션 앙상블 낙상 합 {ne:g}, 구성원 평균 낙상 합 {nm:.1f}, 비 {ne / max(nm, 1e-9):.2f}; "
          f"세션마다 앙상블 ≤ 평균 {'예' if K1each else '아니오'})", "",
          "## 동작 품질 (72시험)", "",
          "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in "n0":
        for k in range(3):
            L.append(R.quality(f"P 구성원 seed {k + 1} · {c}", ref[c][k]))
    for (p, c), x in sorted(qual.items()):
        L.append(R.quality(f"{p} · {c}", x))
    passed = bool(V and K2)
    if not V:
        rule = "2 · V 불만족 → 같은 절차를 한 단계 쉬운 크기(+0.02)에서 하는 설계"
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
