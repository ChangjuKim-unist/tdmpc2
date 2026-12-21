"""Design 101, unregistered analysis (등록 안 함): size read from one development log at a time (10 walking s per slot, model F, before
the offset correction), median and range over the 16 logs per cap and condition, argmin and lower bound tau = 0.002.
Usage (simdist image): d101_perlog.py scores_dev.npz"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from d90_lib import Scores  # noqa: E402

z = Scores(sys.argv[1])
caps = z.caps
print("|상한 · 조건|argmin 중앙값 (최소–최대)|아래쪽 경계 τ 0.002 중앙값 (최소–최대)|")
print("|---|---|---|")
for cap in (0.33, 0.36, 0.43, 0.48):
    for c in "n0":
        L = sorted(n for n in z.logs if n.startswith(f"pcap{round(cap * 100)}_{c}_"))
        a, b = [], []
        for n in L:
            J = sum(z.z[f"{n}/{s}/A/fine"][z.ticks(n, s, 10)].sum(0) for s in ("s03", "s06"))
            a.append(caps[int(np.argmin(J))])
            b.append(caps[int(np.nonzero(J <= J.min() * 1.002)[0][0])])
        print(f"|{cap:.2f} · {c}|{np.median(a):.2f} ({min(a):.2f}–{max(a):.2f})|{np.median(b):.2f} ({min(b):.2f}–{max(b):.2f})|")
