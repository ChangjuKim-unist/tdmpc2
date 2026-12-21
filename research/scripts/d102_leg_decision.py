"""Design 102, unregistered analysis (등록 안 함): when does the sequential class rule decide on the fault-free and leg K_p 0 logs,
what does it say, and how many falls happen before the decision? Same draws as d102_dev.py (rng 102, M random 6-log sets per group
and condition, identification 10 s per slot, logs concatenated as s03, s06 of log 1, then log 2, ...).
Settings: the design-102 choice (0.998, 1.05, end) and design 72 (0.98, 1.05, 250).
Falls before the decision = walking falls and settling falls up to the scored tick at which the rule stops (whole walk if it never
stops early). Usage (simdist image): d102_leg_decision.py FREE.npz [M]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import Scores  # noqa: E402
from d102_dev import SLOTS, Steps  # noqa: E402
import d90_lib as L  # noqa: E402

T = 10
SETTINGS = {"설계 102 (0.998 · 1.05 · 끝)": (0.998, 1.05, 10 ** 9), "설계 72 (0.98 · 1.05 · 250)": (0.98, 1.05, 250)}


def falls_curve(F, names):
    """Cumulative walking and settling falls at each scored tick of the concatenated set."""
    w, s, ow, os_ = [], [], 0, 0
    for n in names:
        for sp in SLOTS:
            m = F.ticks(n, sp, T)
            t = F.z[f"{n}/{sp}/tick"][m]
            fw = F.z[f"{n}/{sp}/fall"][t + 1] if len(t) else np.zeros(0, int)
            fs = F.z[f"{n}/{sp}/setfall"][t + 1] if len(t) else np.zeros(0, int)
            w.append(fw + ow)
            s.append(fs + os_)
            end, _, a, b = F.cut(n, sp, T)
            ow, os_ = ow + a, os_ + b
    return np.concatenate(w), np.concatenate(s), ow, os_


def decide_at(st, fam, none, accept, margin, min_none):
    """(class, block index at which the rule stops or None if it runs to the end)."""
    b, r, mg, n = st
    fault = (b != none) & (r < accept) & (n >= L.MIN_FAULT) & (mg >= margin)
    stop_none = (n >= min_none) & (r >= accept)
    kf = int(np.argmax(fault)) if fault.any() else len(b)
    kn = int(np.argmax(stop_none)) if stop_none.any() else len(b)
    if kf < kn:
        return fam[b[kf]], kf
    if kn < kf:
        return "none", kn
    return (fam[b[-1]] if b[-1] != none and r[-1] < accept else "none"), None


def main():
    F = Scores(sys.argv[1])
    M = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    SF = Steps(F)

    def logs(prefix, cond):
        return sorted(n for n in F.logs if n.startswith(f"{prefix}_{cond}_"))

    rng = np.random.default_rng(102)
    draws = {(g, c): [list(rng.choice(logs(g, c), 6, replace=False)) for _ in range(M)]
             for g in ("none", "legFL0", "legRR0") for c in "n0"}
    for sname, (a, m, mn) in SETTINGS.items():
        print(f"\n### {sname}\n")
        print("|무리 · 조건|판정 분포|판정 시점 중앙값 (초) [최대]|판정 전 걷기 낙상 평균 [최대]|판정 전 안정화 낙상 평균|끝까지 걸었을 때 걷기 낙상|")
        print("|---|---|---:|---:|---:|---:|")
        for (g, c), D in sorted(draws.items()):
            cls_count, secs, fw, fs, tot = {}, [], [], [], []
            for names in D:
                st = SF.run(names, T)
                k, kb = decide_at(st, SF.fam, SF.none, a, m, mn)
                cls_count[k] = cls_count.get(k, 0) + 1
                w, s, ow, os_ = falls_curve(F, names)
                n = st[3]
                i = (n[kb] - 1) if kb is not None else len(w) - 1
                secs.append((n[kb] if kb is not None else n[-1]) / 50)
                fw.append(int(w[i]) if kb is not None else ow)
                fs.append(int(s[i]) if kb is not None else os_)
                tot.append(ow)
            dist = ", ".join(f"{k} {100 * v / M:.0f}%" for k, v in sorted(cls_count.items(), key=lambda x: -x[1]))
            print(f"|{g} · {c}|{dist}|{np.median(secs):.0f} [{max(secs):.0f}]|{np.mean(fw):.1f} [{max(fw)}]|{np.mean(fs):.1f}|{np.mean(tot):.1f}|")


if __name__ == "__main__":
    main()
