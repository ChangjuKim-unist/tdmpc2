"""Design 80 report. F1 (identification): every session's first log decides the cap class and the offset-corrected size of
replicate A is within +-0.05 of 0.37. F2 (walking): in every session with a student set, the students alone at actual cap 0.37
in the session's condition walk as well as the design-79 true-size students T (d79_t) in that condition, by the design-79 rule
(falls <= falls_T + max(5, ceil(0.25 falls_T)) and the 95 % upper bound of the paired return difference >= 0; 6 units, 72
trials, same initial states). Pass = F1 and F2. Identification-collection falls are reported (no criterion).
Usage: d80_report.py RUN_ROOT D79_ROOT OUT_DIR"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402


def main():
    root, d79, out = (Path(x) for x in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    ident = json.loads((root / "identification.json").read_text())
    L = ["# 오프셋 보정 식별 → 재학습 → 보행 (설계 80)", ""]
    L += ["## F1 · 식별 (복제 A 판정, B 보조)", "",
          "|세션|첫 로그 결정|원래 크기|오프셋|보정 크기|오차|B 보정 크기|식별 로그 낙상|오프셋 보행 낙상|",
          "|---|---|---:|---:|---:|---:|---:|---|---|"]
    F1 = True
    for key, s in ident.items():
        a = s["A"]
        ok = a["cls"] == "cap" and abs(a["err"]) <= 0.05 + 1e-9
        F1 &= ok
        L.append(f"|{key}|{a['decision']}|{a['raw']:.2f}|{a['offset']:+.2f}|{a['corrected']:.2f}|{a['err']:+.2f}|"
                 f"{s['B']['corrected']:.2f}|{s['falls_tests']}|{s['falls_offsets']}|")
    L += ["", f"F1 · {'만족' if F1 else '불만족'}", "", "## F2 · 보행 (실제 상한 0.37, 학생만, 세션 조건)", "",
          "|세션|학생 (재학습 범위)|return − T 단위별|평균|95% 구간|낙상 / T|기준|", "|---|---|---|---:|---:|---:|---|"]
    F2, res, qual = True, {}, {}
    for key, s in ident.items():
        if "prefix" not in s:
            F2 = False
            L.append(f"|{key}|없음 (종류 {s['A']['cls']})|—|—|—|—|불만족|")
            continue
        x = R.rows_of(root, "0.37", s["prefix"], s["cond"])
        t = R.rows_of(d79, "0.37", "d79_t", s["cond"])
        c = R.like_true(x, t)
        F2 &= c["ok"]
        res[key] = c
        qual[(s["prefix"], s["cond"])] = x
        L.append(f"|{key}|{s['prefix']} U({s['lo']:.2f}, {s['hi']:.2f})|{' '.join(f'{v:+.2f}' for v in c['diff'])}|{c['mean']:+.2f}|"
                 f"[{c['lo']:+.2f}, {c['hi']:+.2f}]|{c['falls'][0]} / {c['falls'][1]}|{'만족' if c['ok'] else '불만족'}|")
    L += ["", f"F2 · {'만족' if F2 else '불만족'}", "", "### 동작 품질 (72시험)", "",
          "|학생 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cond in "n0":
        R.ARMS[f"T_{cond}"] = f"T 참 크기 · {cond}"
        L.append(R.quality(R.ARMS[f"T_{cond}"], R.rows_of(d79, "0.37", "d79_t", cond)))
    for (p, cond), x in sorted(qual.items()):
        L.append(R.quality(f"{p} · {cond}", x))
    passed = F1 and F2
    if passed:
        rule = "1 · 통과 → 식별 3분 + 오프셋 보행을 방법과 실기 계획에 넣는 안을 사용자에게 보고"
    elif F1:
        rule = "2 · F1 만족, F2 불만족 → 위쪽으로 치우친 재학습 범위 설계"
    else:
        rule = "3 · F1 불만족 → 사용자 보고"
    L[1:1] = ["", f"**종합 판정** · {'통과' if passed else '미통과'} (F1 {'만족' if F1 else '불만족'}, F2 {'만족' if F2 else '불만족'}). "
              f"다음 단계 규칙: {rule}.", ""]
    (out / "paired.json").write_text(json.dumps(dict(passed=passed, F1=F1, F2=F2, rule=rule, walking=res, identification=ident),
                                                indent=1, default=float) + "\n")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
