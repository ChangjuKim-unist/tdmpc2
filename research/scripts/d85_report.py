"""Design 85 report: end-to-end IRG at true cap 0.43 (identify with offset correction -> skewed retraining U(c, c + 0.10) with
PPO seeds 1..NS -> seed ensemble) against the true-size reference P = per-trial mean of d85_t_p{1,2,3} (U(0.41, 0.45)).
- K2 (pass): in every session the ensemble {prefix}_ens satisfies the design-79 rule against P in the session's condition
  (falls <= falls_P + max(5, ceil(0.25 falls_P)) and the 95% upper bound of return - P >= 0); a session whose first log is not
  read as a cap fault has no student and fails K2.
- K1 (ensemble gain, nuisance sessions): ensemble falls <= the members' mean falls (alone) in every nuisance session, and the sum
  of ensemble falls <= 0.6 x the sum of the members' mean falls.
Usage: d85_report.py RUN_ROOT NS OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d81_report as Q  # noqa: E402

CAP = "0.43"


def main():
    root, ns, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    ident = json.loads((root / "identification.json").read_text())
    ref = {c: [R.rows_of(root, CAP, f"d85_t_p{k}", c) for k in (1, 2, 3)] for c in "n0"}
    P = {c: Q.pooled(*ref[c]) for c in "n0"}
    L = ["# 끝까지 확인: 새 고장 크기 0.43 (설계 85)", "", "## 식별 (복제 A, 오프셋 보정)", "",
         "|세션|종류 결정|원래 크기|오프셋|보정 크기 c|오차|재학습 범위|0.43 포함|", "|---|---|---:|---:|---:|---:|---|---|"]
    for key, s in ident.items():
        a = s["A"]
        rng = f"U({s['lo']:.2f}, {s['hi']:.2f})" if "prefix" in s else "없음"
        cover = "예" if "prefix" in s and s["lo"] - 1e-9 <= 0.43 <= s["hi"] + 1e-9 else "아니오"
        L.append(f"|{key}|{a['decision']}|{a['raw']:.2f}|{a['offset']:+.2f}|{a['corrected']:.2f}|{a['err']:+.2f}|{rng}|{cover}|")
    L += ["", f"## 시험 (실제 상한 {CAP}, 세션 조건, 72시험) · seed 앙상블 대 기준 P", "",
          f"|세션|앙상블 낙상|구성원 낙상 (seed 1–{ns})|구성원 평균|P 낙상|앙상블 return − P [95%]|K2|",
          "|---|---:|---|---:|---:|---:|---|"]
    K2, K1each, ne, nm = True, True, 0.0, 0.0
    res, qual = dict(sessions={}), {}
    for key, s in ident.items():
        if "prefix" not in s:
            K2 = False
            L.append(f"|{key}|학생 없음|||||불만족|")
            continue
        p, cond = s["prefix"], s["cond"]
        e = R.rows_of(root, CAP, f"{p}_ens", f"{cond}_s0")
        f = [R.falls(R.rows_of(root, CAP, f"{p}_p{k}", cond)) for k in range(1, ns + 1)]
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
          "## 기준 P의 구성 (참 크기 U(0.41, 0.45), PPO seed 1–3, 학생만)", "",
          "|조건|seed 1|seed 2|seed 3|P 낙상|", "|---|---:|---:|---:|---:|"]
    for c in "n0":
        L.append(f"|{c}|{'|'.join(str(R.falls(x)) for x in ref[c])}|{sum(r['falls'] for r in P[c]):.1f}|")
    L += ["", "## 동작 품질 (72시험)", "",
          "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in "n0":
        L.append(R.quality(f"P 구성원 seed 1 · {c}", ref[c][0]))
    for (p, c), x in sorted(qual.items()):
        L.append(R.quality(f"{p} · {c}", x))
    if K2:
        rule = "1 · 통과 → 사용자 보고: 방법(식별 + 오프셋 + 위로 치우친 범위 + seed 앙상블)과 논문·실기 계획 제안"
    elif K1:
        rule = "2 · K2 불만족, K1 만족 → 실패한 범위에 구성원을 늘리는(PPO seed 추가) 설계"
    else:
        rule = "3 · K1 불만족 → 사용자 보고"
    L[1:1] = ["", f"**종합 판정** · {'통과' if K2 else '미통과'} (K2 {'만족' if K2 else '불만족'}, K1 {'만족' if K1 else '불만족'}). "
              f"다음 단계 규칙: {rule}.", ""]
    res.update(passed=K2, K1=K1, K2=K2, rule=rule, nuisance_ens=ne, nuisance_mean=nm, ns=ns)
    (out / "paired.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
