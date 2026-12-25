"""Design 129 check R and the post-reset table. For every log folder matched by the patterns (student logs or switch logs, slots s03 and
s06), the post-reset holds (runs of settling rows) of each slot: the first starts at row 0, every later one follows a reset after a
fall. R: at the first row of every later hold the joint angles (proprio columns 9-20) equal the slot's row 0 within 0.05 rad and the
joint speeds (columns 21-32) are all within 0.05 rad/s of 0 (the re-stand writes the first reset's joint angles with zero speed; row 0
itself shows joint speeds up to about 20 rad/s, so the speeds are not compared with it).
Printed per cell (folder name without the seed): later holds, the share that passes R, and the median tilt (deg, from projected
gravity) at the last row of the first holds and of the later holds. Last line "R ok" when at least 99 % of all later holds pass and
there is at least one, else "R FAIL". Usage (simdist image): d129_restand_check.py PATTERN [PATTERN ...]"""
import glob
import sys
from pathlib import Path

import numpy as np

TOL, SHARE = 0.05, 0.99


def tilt(p):
    return float(np.degrees(np.arccos(np.clip(-p[8], -1.0, 1.0))))


def holds(s):
    out, i = [], 0
    while i < len(s):
        if s[i]:
            j = i
            while j < len(s) and s[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def main():
    cells = {}
    for pat in sys.argv[1:]:
        for d in sorted(glob.glob(pat)):
            key = "_".join(Path(d).name.split("_")[:-1])
            c = cells.setdefault(key, {"later": 0, "ok": 0, "t1": [], "tl": []})
            for slot in ("s03", "s06"):
                f = Path(d) / slot / "observations.npz"
                if not f.exists():
                    continue
                with np.load(f) as z:
                    p, s = z["proprio"], z["settling"].astype(bool)
                for k, (i, j) in enumerate(holds(s)):
                    if j >= len(s):
                        continue  # the slot ends inside this hold
                    if k == 0:
                        c["t1"].append(tilt(p[j - 1]))
                        continue
                    c["later"] += 1
                    c["tl"].append(tilt(p[j - 1]))
                    c["ok"] += int(np.abs(p[i, 9:21] - p[0, 9:21]).max() <= TOL and np.abs(p[i, 21:33]).max() <= TOL)
    print("|칸|뒤 리셋 정지 구간|R 맞음|첫 정지 끝 기울기 중앙값 (도)|뒤 정지 끝 기울기 중앙값 (도)|")
    print("|---|---:|---:|---:|---:|")
    later = ok = 0
    for k in sorted(cells):
        c = cells[k]
        later += c["later"]; ok += c["ok"]
        share = f"{c['ok'] / c['later']:.0%}" if c["later"] else "-"
        tl = f"{np.median(c['tl']):.0f}" if c["tl"] else "-"
        print(f"|{k}|{c['later']}|{share}|{np.median(c['t1']):.0f}|{tl}|")
    print()
    good = later > 0 and ok >= SHARE * later
    print(f"R {'ok' if good else 'FAIL'} ({ok} of {later} later post-reset holds start from the slot's first joint state)")


if __name__ == "__main__":
    main()
