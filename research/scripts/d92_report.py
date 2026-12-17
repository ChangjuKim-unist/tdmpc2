"""Design 92 report: the design-87 true-size teachers alone vs their students at cap 0.33 (falls over 72 trials while the policy controls).
Rule: mean teacher falls under the nuisances <= 25 -> the distillation loses the walk (next: more DAgger); > 25 -> the teacher cannot walk
(next: longer PPO). Usage: d92_report.py RUN D87_RUN PILOT"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402

run, d87, pilot = (Path(x) for x in sys.argv[1:4])


def split(x):
    return " / ".join(str(sum(r["falls"] for r in x if r["speed"] == s)) for s in (0.3, 0.6))


print("|조건|PPO seed|선생 낙상 (0.3 / 0.6 m/s)|학생 낙상 (0.3 / 0.6 m/s)|선생 return|학생 return|선생 − 학생 [95%]|\n|---|---|---|---|---:|---:|---:|")
out = {}
for c in "n0":
    T = [R.rows_of(run, "0.33", f"d87_teacher_p{k}", c) for k in (1, 2, 3)]
    S = [R.rows_of(d87, "0.33", f"d87_t_p{k}", c) for k in (1, 2, 3)]
    for k, (t, s) in enumerate(zip(T, S), 1):
        p = R.paired(t, s)
        print(f"|{c}|{k}|{R.falls(t)} ({split(t)})|{R.falls(s)} ({split(s)})|{np.mean([r['ret'] for r in t]):.2f}|{np.mean([r['ret'] for r in s]):.2f}|"
              f"{p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]|")
    e = R.rows_of(pilot, "0.33", "d87_t_ens3", f"{c}_s0")
    out[c] = dict(teacher=[R.falls(t) for t in T], student=[R.falls(s) for s in S], ensemble=R.falls(e))
    print(f"|{c}|평균|{np.mean(out[c]['teacher']):.1f}|{np.mean(out[c]['student']):.1f} (앙상블 {out[c]['ensemble']})||||")
print("\n|정책 · 조건|첫 return|낙상|분당 낙상|평균 전진 (m)|행동 변화|토크 (N·m)|상한 도달 (%)|흔들림 (rad/s)|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for c in "n0":
    for k in (1, 2, 3):
        print(R.quality(f"선생 {k} · {c}", R.rows_of(run, "0.33", f"d87_teacher_p{k}", c)))
m = float(np.mean(out["n"]["teacher"]))
out["cause"] = "distillation" if m <= 25 else "teacher"
print(f"\n교란 아래 선생 평균 낙상 {m:.1f} (한도 25) → 원인: {'증류' if m <= 25 else '선생'}")
(run / "diagnosis.json").write_text(json.dumps(out, indent=1) + "\n")
