"""Design 113 (registered, design 111 rule 2): fall-masked evidence. Copies a d90_extract score file (d90_lib.Scores layout) and drops
every scored row whose log tick t lies within [f - 50, f + 25] of a walking fall at log row f (fall_after on a non-settling row, i.e.
1 s before to 0.5 s after the fall at 50 Hz) from the tick array and from every per-row score array of the slot (A/B fine and
coarse). walk, fall and setfall (per log row) are kept, so walking time and fall counts are unchanged; only the class and size sums
lose the masked rows. Prints the share of scored rows dropped per log group.
Usage (simdist image): d113_mask.py IN.npz OUT.npz [BEFORE AFTER]"""
import sys

import numpy as np


def main():
    src, out = sys.argv[1], sys.argv[2]
    before, after = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (50, 25)
    with np.load(src) as z:
        Z = {k: z[k] for k in z.files}
    slots = sorted({k.rsplit("/", 1)[0] for k in Z if k.endswith("/tick")})
    kept, total = {}, {}
    for key in slots:
        tick, fall = Z[f"{key}/tick"], Z[f"{key}/fall"]
        rows = np.nonzero(np.diff(np.concatenate([[0], fall])) > 0)[0]  # log rows whose step ended in a walking fall
        keep = np.ones(len(tick), bool)
        for f in rows:
            keep &= ~((tick >= f - before) & (tick <= f + after))
        for k in [x for x in Z if x.startswith(key + "/") and x.count("/") >= 3]:
            assert len(Z[k]) == len(tick), (k, len(Z[k]), len(tick))
            Z[k] = Z[k][keep]
        Z[f"{key}/tick"] = tick[keep]
        g = key.split("_")[0] + "·" + key.split("_")[1]
        kept[g] = kept.get(g, 0) + int(keep.sum())
        total[g] = total.get(g, 0) + len(keep)
    np.savez_compressed(out, **Z)
    for g in sorted(total):
        print(f"D113 mask {src} {g}: dropped {1 - kept[g] / max(total[g], 1):.1%} of {total[g]} scored rows")


if __name__ == "__main__":
    main()
