"""Design 63 report: fault removed at tick 500 (no reset). Per fault, IRG (recovery detection on) - keep (off) on the
post-removal return (log means of 12 trials, 95% paired t, df 5) and post-removal falls; DR student as reference."""
import argparse
import json
from pathlib import Path

import numpy as np

T5 = 2.5706
FAULTS = {"cap": ((24, 25, 26, 27, 28, 29), "토크 상한 30% → 100%"), "leg": ((36, 37, 38, 39, 40, 41), "FL K_p 0 → 정상")}
NAMES = {"d63_irg": "IRG (회복 감지 켬)", "d63_keep": "시작 제어기 유지 (회복 감지 끔)", "d63_dr": "DR 학생 (참고)"}


def load(raw, arm, log):
    d = json.loads((raw / "eval" / str(log) / arm / "planner_eval.json").read_text())
    return d["protocol"]["post_removal"], d["protocol"].get("guard", {}), d["rows"]


def per_log(raw, arm, logs, key):
    return np.array([np.mean(load(raw, arm, l)[0][key]) for l in logs])


def paired(raw, a, b, logs):
    d = per_log(raw, a, logs, "return_") - per_log(raw, b, logs, "return_")
    half = T5 * d.std(ddof=1) / np.sqrt(len(d))
    return dict(diff=d.tolist(), mean=float(d.mean()), lo=float(d.mean() - half), hi=float(d.mean() + half))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cap", type=Path, required=True, help="design-49 root copy (eval/LOG/ARM)")
    p.add_argument("--leg", type=Path, required=True, help="design-62 root copy")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    roots = {"cap": a.cap, "leg": a.leg}
    out, lines = {}, ["# Go1 도중 정상 복귀 (설계 63)", ""]
    verdict = {}
    for f, (logs, title) in FAULTS.items():
        raw = roots[f]
        falls = {arm: int(sum(sum(load(raw, arm, l)[0]["falls"]) for l in logs)) for arm in NAMES}
        r = paired(raw, "d63_irg", "d63_keep", logs)
        r["falls"] = (falls["d63_irg"], falls["d63_keep"])
        r["passed"] = bool(r["lo"] > 0 and falls["d63_irg"] <= falls["d63_keep"])
        ref = paired(raw, "d63_irg", "d63_dr", logs)
        verdict[f] = r["passed"]
        trips = []
        for l in logs:
            post, guard, _ = load(raw, "d63_irg", l)
            tt = [t for t, tr in zip(guard.get("trip_tick", []), guard.get("tripped", [])) if tr]
            trips.append((sum(guard.get("tripped", [])), sum(guard.get("decision", [])), [int(t) for t in tt]))
        out[f] = dict(irg_vs_keep=r, irg_vs_dr=ref, falls=falls, trips=trips)
        lines += [f"## {title}", "", f"**판정** · {'통과' if r['passed'] else '미통과'} (IRG − 유지 하한 > 0 이고 복귀 뒤 낙상 IRG ≤ 유지).", "",
                  "### IRG − 시작 제어기 유지 (로그별 복귀 뒤 자력 보행 return 차이)", "",
                  "|" + "|".join(f"로그 {l}" for l in logs) + "|평균|95% 구간|복귀 뒤 낙상 IRG / 유지|", "|" + "---:|" * 9]
        lines.append("|" + "|".join(f"{d:+.2f}" for d in r["diff"]) + f"|{r['mean']:+.2f}|[{r['lo']:+.2f}, {r['hi']:+.2f}]|{r['falls'][0]} / {r['falls'][1]}|")
        lines += ["", "### 복귀 뒤 10초 (72시험)", "", "|제어기|return 평균|낙상|분당 낙상|평균 전진 (m)|", "|---|---:|---:|---:|---:|"]
        for arm, name in NAMES.items():
            ret = per_log(raw, arm, logs, "return_").mean()
            sec = sum(sum(load(raw, arm, l)[0]["seconds"]) for l in logs)
            dx = np.mean([np.mean(load(raw, arm, l)[0]["displacement_m"]) for l in logs])
            lines.append(f"|{name}|{ret:.2f}|{falls[arm]}|{falls[arm] / max(sec, 1e-9) * 60:.2f}|{dx:.2f}|")
        lines += ["", f"참고 · IRG − DR 학생: {ref['mean']:+.2f} [{ref['lo']:+.2f}, {ref['hi']:+.2f}] (판정 안 함).", "",
                  "### 회복 감지 (IRG)", "", "|로그|학생 시작|넘어감|넘어간 tick|", "|---|---:|---:|---|"]
        for l, (n_trip, n_dec, tt) in zip(logs, trips):
            lines.append(f"|{l}|{n_dec}/12|{n_trip}/12|{', '.join(map(str, tt)) or '—'}|")
        lines.append("")
    passed = all(verdict.values())
    lines.insert(2, f"**종합 판정** · {'통과' if passed else '미통과'} (두 고장 모두 통과해야 통과). 고장은 tick 500(10초)에 리셋 없이 사라진다.")
    lines.insert(3, "")
    out["passed"] = passed
    (a.out / "paired.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
