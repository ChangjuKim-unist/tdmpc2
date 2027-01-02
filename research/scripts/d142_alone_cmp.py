"""Design 142 alone-rerun audit (infrastructure check for two jobs per GPU; d142_alone_audit.sh): compare an original output with its
rerun alone on a GPU. log ORIG RERUN: the slots s03 and s06 (every .npz array exactly equal, every other file byte-equal except run.log,
image-id.txt, lock) and truth.txt. eval ORIG RERUN: planner_eval.json rows and quality exactly equal. Prints one line per item
("IDENTICAL ..." or "DIFFERS ..."); exit 1 if any differs. Usage: d142_alone_cmp.py log|eval ORIG RERUN [log|eval ORIG RERUN ...]
Design 147 option D142_TOL (main-session tolerance of 2027-01-01; unset = exact comparison as design 142): an evaluation whose rows differ
only within tolerance passes as "WITHIN TOL": per row the falls (active_falls, total_falls) and the planner seeds are identical and the
returns (first_return, first_controlled_return, active_return) differ by at most D142_TOL; quality is not judged.
Log jobs must still be identical at array level.
Design 152 option D142_RET_ONLY=1 (main-session rule of 2027-01-02, fixed before the design-152 stage B data; unset = unchanged): an
evaluation whose falls, planner seeds and speeds are identical and that differs only in return beyond D142_TOL is printed "RETURN ONLY",
counted apart and does not make the exit status 1 (the same policy name fixes route and class). Logs and any other difference still do."""
import json
import os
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


TOL = float(os.environ["D142_TOL"]) if os.environ.get("D142_TOL") else None  # design 147
RET_ONLY = os.environ.get("D142_RET_ONLY", "") == "1"  # design 152
RET = ("first_return", "first_controlled_return", "active_return")
EXACT = ("active_falls", "total_falls", "planner_seed", "speed")


def eval_diff(a, b):
    da, db = (json.loads((p / "planner_eval.json").read_text()) for p in (a, b))
    bad = [k for k, x, y in (("rows", da["rows"], db["rows"]), ("quality", da["protocol"]["quality"], db["protocol"]["quality"])) if x != y]
    if TOL is None or not bad:
        return bad, len(da["rows"])
    ra, rb = da["rows"], db["rows"]  # design 147: tolerance
    if len(ra) != len(rb) or any(x.get(k) != y.get(k) for x, y in zip(ra, rb) for k in EXACT):
        return ["falls or seeds differ"], len(ra)
    md = max(abs(float(x[k]) - float(y[k])) for x, y in zip(ra, rb) for k in RET)
    if md > TOL + 1e-12:
        return [f"return differs by {md:.3f} > {TOL}"], len(ra)
    return [f"WITHIN TOL: falls and seeds equal, max return difference {md:.3f}"], len(ra)


def main():
    args, n_bad, n, n_tol, n_ret = sys.argv[1:], 0, 0, 0, 0
    for i in range(0, len(args), 3):
        mode, a, b = args[i], Path(args[i + 1]), Path(args[i + 2])
        bad, m = (log_diff if mode == "log" else eval_diff)(a, b)
        tol = len(bad) == 1 and bad[0].startswith("WITHIN TOL")  # design 147
        ret = RET_ONLY and mode == "eval" and len(bad) == 1 and bad[0].startswith("return differs by")  # design 152
        n += 1
        n_bad += bool(bad) and not tol and not ret
        n_tol += tol
        n_ret += ret
        print(("WITHIN TOL " if tol else "RETURN ONLY " if ret else "DIFFERS " if bad else "IDENTICAL ") + f"{mode} {a} ({m} {'files' if mode == 'log' else 'rows'})"
              + (": " + "; ".join(bad[:5]) if bad else ""))
    if TOL is None:
        print(f"ALONE AUDIT {'identical' if not n_bad else 'MISMATCH'}: {n - n_bad} of {n} identical")
    else:
        print(f"ALONE AUDIT {'within tolerance' if not n_bad else 'MISMATCH'} (tolerance {TOL}): {n - n_bad - n_tol - n_ret} identical, {n_tol} within "
              f"tolerance, {n_bad} outside, of {n}" + (f"; {n_ret} return only (falls and seeds equal; recorded, not blocking)" if RET_ONLY else ""))
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
