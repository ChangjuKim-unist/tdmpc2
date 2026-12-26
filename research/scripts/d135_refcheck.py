"""Design 135 rule addition (coordinator flag, registered before any K2A result): reference validity of every K2A cell.
For each ALL cell (K_p k x condition) of RUN/routed/identification_a{K}.json: the nominal reference d119_k099 under the same ALL fault
is checked against the design-103 V limits (falls in the 72 tests <= 25 with nuisance n, <= 5 without); a cell over the limit is
"reference invalid". Per cell: the sessions and their routes, nominal falls, G falls (a{K}_d128_g_ens), the ALL specialist's falls
(a{K}_d135_all_ens), and the fall cost of the nominal route against G (nominal falls - G falls, per session routed to nominal).
Final line: "ALL LINE not solved" if any session of a reference-invalid cell went to the nominal route (a K2A pass there does not count
as the ALL line being solved), else "ALL LINE no nominal route in reference-invalid cells".
Usage (simdist image): d135_refcheck.py RUN OFF"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402

LIMIT = {"n": 25, "0": 5}  # design 103 V


def main():
    run, off = Path(sys.argv[1]).resolve(), sys.argv[2]
    unsolved = False
    print("|칸|세션 (경로)|공칭 낙상|참조|G 낙상|ALL 앙상블 낙상|공칭 경로의 낙상 비용 (공칭 − G, 세션당)|")
    print("|---|---|---:|---|---:|---:|---:|")
    for p in sorted((run / "routed").glob("identification_a*.json")):
        k = p.stem.split("_a")[1]
        ident = json.loads(p.read_text())
        for c in "n0":
            S = {key: s["route"] for key, s in ident.items() if s["cond"] == c}
            fn = R.falls(R.rows_of(run, "1.00", f"a{k}_d119_k099_ens", f"{c}_s{off}"))
            fg = R.falls(R.rows_of(run, "1.00", f"a{k}_d128_g_ens", f"{c}_s{off}"))
            fa = R.falls(R.rows_of(run, "1.00", f"a{k}_d135_all_ens", f"{c}_s{off}"))
            valid = fn <= LIMIT[c]
            nom = [key for key, r in S.items() if r in ("nominal", "none")]
            if not valid and nom:
                unsolved = True
            cost = f"{fn - fg:+d} × {len(nom)}" if nom else "–"
            print(f"|ALL {k} · {c}|{', '.join(f'{key} ({r})' for key, r in S.items())}|{fn}|{'유효' if valid else '무효 (참조 무효)'}|{fg}|{fa}|{cost}|")
    print("\nALL LINE " + ("not solved (a session of a reference-invalid cell went to the nominal route)" if unsolved
                           else "no nominal route in reference-invalid cells"))


if __name__ == "__main__":
    main()
