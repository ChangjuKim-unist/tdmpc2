"""Design 128: the shakiness threshold of the guard (design 127 rule 2): the largest roll-pitch rate RMS (protocol quality
roll_pitch_rate_rms, one value per test) among F1's tests without any fall (total_falls == 0) at caps 0.36 and 0.43, both conditions,
on the design-117 evaluation seeds (offset OFF). Prints the count of tests, the 50/95/100th percentiles and "THRESHOLD x".
Usage (any python3): d128_threshold.py D117_RUN OFF [PREFIX (default d95_k028_ens)]"""
import json
import sys
from pathlib import Path


def main():
    run, off = Path(sys.argv[1]), int(sys.argv[2])
    pre = sys.argv[3] if len(sys.argv) > 3 else "d95_k028_ens"
    v = []
    for cap in ("0.36", "0.43"):
        for c in "n0":
            for u in range(6):
                d = json.loads((run / "eval" / cap / str(u) / f"{pre}_{c}_s{off}" / "planner_eval.json").read_text())
                q = d["protocol"]["quality"]["roll_pitch_rate_rms"]
                assert len(q) == len(d["rows"])
                v += [x for x, r in zip(q, d["rows"]) if r["total_falls"] == 0]
    v.sort()
    pct = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]  # noqa: E731
    print(f"{pre} fall-free tests at 0.36/0.43: {len(v)}; roll-pitch rate RMS median {pct(0.5):.4f}, 95th {pct(0.95):.4f}, max {v[-1]:.4f}")
    print(f"THRESHOLD {v[-1]:.6f}")


if __name__ == "__main__":
    main()
