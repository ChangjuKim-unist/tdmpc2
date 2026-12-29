"""Design 142 alone-rerun audit (infrastructure check for two jobs per GPU; d142_alone_audit.sh): compare an original output with its
rerun alone on a GPU. log ORIG RERUN: the slots s03 and s06 (every .npz array exactly equal, every other file byte-equal except run.log,
image-id.txt, lock) and truth.txt. eval ORIG RERUN: planner_eval.json rows and quality exactly equal. Prints one line per item
("IDENTICAL ..." or "DIFFERS ..."); exit 1 if any differs. Usage: d142_alone_cmp.py log|eval ORIG RERUN [log|eval ORIG RERUN ...]"""
import json
import sys
from pathlib import Path

import numpy as np

SKIP = {"run.log", "image-id.txt", "lock", "finished.txt"}


def npz_diff(a, b):
    with np.load(a) as za, np.load(b) as zb:
        if sorted(za.files) != sorted(zb.files):
            return "keys differ"
        for k in za.files:
            x, y = za[k], zb[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                return f"{k} shape/dtype differ"
            if not np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"):
                return f"{k} differs (max {float(np.nanmax(np.abs(x.astype(float) - y.astype(float))))})"
    return None


def log_diff(a, b):
    bad = []
    files = [Path("truth.txt")] + sorted(p.relative_to(a) for s in ("s03", "s06") for p in (a / s).iterdir() if p.is_file() and p.name not in SKIP)
    for f in files:
        if not (b / f).is_file():
            bad.append(f"{f} missing")
        elif f.suffix == ".npz":
            d = npz_diff(a / f, b / f)
            if d:
                bad.append(f"{f}: {d}")
        elif (a / f).read_bytes() != (b / f).read_bytes():
            bad.append(f"{f} text differs")
    return bad, len(files)


def eval_diff(a, b):
    da, db = (json.loads((p / "planner_eval.json").read_text()) for p in (a, b))
    bad = [k for k, x, y in (("rows", da["rows"], db["rows"]), ("quality", da["protocol"]["quality"], db["protocol"]["quality"])) if x != y]
    return bad, len(da["rows"])


def main():
    args, n_bad, n = sys.argv[1:], 0, 0
    for i in range(0, len(args), 3):
        mode, a, b = args[i], Path(args[i + 1]), Path(args[i + 2])
        bad, m = (log_diff if mode == "log" else eval_diff)(a, b)
        n += 1
        n_bad += bool(bad)
        print(("DIFFERS " if bad else "IDENTICAL ") + f"{mode} {a} ({m} {'files' if mode == 'log' else 'rows'})" + (": " + "; ".join(bad[:5]) if bad else ""))
    print(f"ALONE AUDIT {'identical' if not n_bad else 'MISMATCH'}: {n - n_bad} of {n} identical")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
