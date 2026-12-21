"""Design 101, unregistered analysis (등록 안 함): why the design-72 class rule rejects "cap" at 0.43 without nuisance. For each cap and
condition, over the 16 development logs in sets of 6 (all C(16, 6) is too many: 300 fixed random sets, seed 1011), with 10 walking s
per slot: the class the rule returns, the tick at which it stops, and the final ratio cum[best cap]/cum[none] and cum[best cap]/
cum[best other family] over all ticks (no early stop). Usage (simdist image): d101_class_dev.py scores_dev.npz"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import Scores, cls  # noqa: E402

z = Scores(sys.argv[1])
fam, none = [cls(h) for h in z.names], z.names.index("none")
capi = [i for i, f in enumerate(fam) if f == "cap"]
rng = np.random.default_rng(1011)
print("coarse hypotheses:", ", ".join(z.names))
print("|상한 · 조건|규칙의 판정 (300개 묶음)|멈춘 시점 중앙값 (틱)|전체 자료 비율: 최선 상한 / 고장 없음 (중앙값)|최선 상한 / 다른 종류 최선 (중앙값)|최선 가설 (전체 자료)|")
print("|---|---|---:|---:|---:|---|")
for cap in (0.33, 0.36, 0.43, 0.48):
    for c in "n0":
        L = sorted(n for n in z.logs if n.startswith(f"pcap{round(cap * 100)}_{c}_"))
        res, stop, r_none, r_other, best = Counter(), [], [], [], Counter()
        for _ in range(300):
            ti = list(rng.choice(L, 6, replace=False))
            k, n, exh = z.decide(ti, 10, "A")
            res[k + (" (끝까지)" if exh else "")] += 1
            stop.append(n)
            cum = sum(z.z[f"{x}/{s}/A/coarse"][z.ticks(x, s, 10)].sum(0, dtype=np.float64) for x in ti for s in ("s03", "s06"))
            b = min(capi, key=lambda i: cum[i])
            r_none.append(cum[b] / cum[none])
            r_other.append(min(cum[j] for j in range(len(cum)) if fam[j] != "cap") / cum[b])
            best[z.names[int(np.argmin(cum))]] += 1
        print(f"|{cap:.2f} · {c}|{', '.join(f'{k} {v}' for k, v in res.most_common())}|{np.median(stop):.0f}|"
              f"{np.median(r_none):.4f}|{np.median(r_other):.4f}|{', '.join(f'{k} {v}' for k, v in best.most_common(3))}|")
