"""Design 66 report: part A identification under nuisances (identification.json) and part B, per fault, IRG vs FT, consensus
fallback and DR student under the same nuisances on first-controlled-episode return and falls, with the nuisance effect
(same system with and without nuisances, design 52 / 62 evaluations) as a diagnostic."""
import argparse
import json
from pathlib import Path

import numpy as np

import d49_report
import d53_report

FAULTS = {"cap": ((24, 25, 26, 27, 28, 29), "토크 상한 30%", "irg7", "d43_dr"), "leg": ((36, 37, 38, 39, 40, 41), "FL K_p = 0", "d65_irg", "dr_student")}  # leg reference: design 65 IRG (new kappa), as registered
COMP = ("d66_ft", "d66_fallback", "d66_dr")
NAMES = {"d66_irg": "IRG", "d66_ft": "FT", "d66_fallback": "consensus fallback", "d66_dr": "DR 학생",
         "ref_irg": "IRG (교란 없음)", "ref_dr": "DR 학생 (교란 없음)"}


def renamed(rows, arm):
    for r in rows:
        r["arm"] = arm
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ident", type=Path, required=True)
    p.add_argument("--cap", type=Path, required=True, help="design-49 root copy with eval/LOG/{d66_*, irg7, dr_student}")
    p.add_argument("--leg", type=Path, required=True, help="design-62 root copy with eval/LOG/{d66_*, irg7c, dr_student}")
    p.add_argument("--nuisance", required=True)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d49_report.NAMES.update(NAMES)
    ident = json.loads(a.ident.read_text())
    lines = ["# Go1 실기 준비: 시뮬레이터–실기 차이(교란) 아래 식별과 제어 (설계 66)", "", f"교란: {a.nuisance}.", ""]
    b_pass = {}
    out = dict(identification=ident)
    for f, (logs, title, ref_arm, _) in FAULTS.items():
        raw = a.cap if f == "cap" else a.leg
        d53_report.LOGS = logs
        rows = [r for arm in ("d66_irg",) + COMP for r in d53_report.rows_of(raw, arm)]
        rows += renamed(d53_report.rows_of(raw, ref_arm), "ref_irg") + renamed(d53_report.rows_of(raw, "dr_student"), "ref_dr")
        falls = {arm: sum(r["active_falls"] for r in rows if r["arm"] == arm) for arm in {r["arm"] for r in rows}}
        cmp = {}
        for c in COMP:
            r = d53_report.paired("d66_irg", c, rows, "first_controlled_return")
            r["falls"] = (falls["d66_irg"], falls[c]); r["passed"] = bool(r["lo"] > 0 and falls["d66_irg"] <= falls[c]); cmp[c] = r
        b_pass[f] = all(r["passed"] for r in cmp.values())
        eff = d53_report.paired("d66_irg", "ref_irg", rows, "first_controlled_return")
        out[f] = dict(comparisons=cmp, falls=falls, nuisance_effect=eff, passed=b_pass[f])
        lines += [f"## B · {title}", "", f"**판정** · {'통과' if b_pass[f] else '미통과'} (세 비교 모두 하한 > 0 이고 IRG 낙상 ≤ 비교군).", "",
                  "|비교군|" + "|".join(f"로그 {l}" for l in logs) + "|평균|95% 구간|낙상 IRG / 비교군|통과|", "|---|" + "---:|" * 9 + "---|"]
        for c in COMP:
            r = cmp[c]
            lines.append(f"|{NAMES[c]}|" + "|".join(f"{d:+.2f}" for d in r["diff"]) +
                         f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|{'예' if r['passed'] else '아니오'}|")
        lines += ["", f"교란 효과(판정 안 함) · IRG 교란 − 교란 없음: {eff['mean']:+.2f} [{eff['lo']:+.2f}, {eff['hi']:+.2f}], 낙상 {falls['d66_irg']} 대 {falls['ref_irg']}.", "",
                  "### 동작 품질 (72시험)", "", d49_report.HEAD, d49_report.SEP] + [d49_report.arm_row(k, rows) for k in ("d66_irg",) + COMP + ("ref_irg", "ref_dr")]
        lines.append("")
    a1, a2 = ident["A1_no_false_fault"], ident["A2_fault_found"]
    lines += ["## A · 식별", "", f"정상 로봇 오수용 없음: {'예' if a1 else '아니오'}. 고장 찾음: {'예' if a2 else '아니오'} (토크 {ident['cap_ok']}/3, 다리 {ident['leg_ok']}/3).", "",
              "|로그|토크 수용|토크 손실비|토크 추정|K_p 가족|K_p 수용|K_p 손실비|K_p 추정|", "|---|---|---:|---:|---|---|---:|---:|"]
    for r in ident["rows"]:
        lines.append(f"|{r['name']}|{'예' if r['cap_accepted'] else '아니오'}|{r['cap_heldout_ratio']:.4f}|{r['cap_estimate']:.2f}|{r['kp_family']}|"
                     f"{'예' if r['kp_accepted'] else '아니오'}|{r['kp_heldout_ratio']:.4f}|{r['kp_estimate']:.2f}|")
    passed = bool(a1 and a2 and all(b_pass.values()))
    lines.insert(2, f"**종합 판정** · {'통과' if passed else '미통과'} (A1 정상 오수용 없음, A2 고장 찾음, B 두 고장 모두 통과).")
    lines.insert(3, "")
    out["passed"] = passed
    (a.out / "paired.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
