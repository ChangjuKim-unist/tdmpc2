"""Design 121: d119_route.py whose fallback sessions carry the key KEY = LO - 0.0001 (4 decimals) in place of LO, so that a fallback
with the same LO as an identified range (F3 = d121_ka, LO 0.28, against the floor range d95_k028) gets its own line in ranges.txt;
the range shown and the coverage test still use LO and HI. Everything else as design 119.
Design 119: route every cap session of a design-117-form run (identification_{cap}.json, d117_identify.py) to a policy.
  cap      : the confirmed cap decision with its size range (top-level "lo", as design 117) -> the identified range ensemble;
  fallback : any other fault outcome -- first set ALL or a leg, or a first-set "cap" the second set did not confirm (A.unconfirmed)
             -> the conservative fixed low-cap ensemble U(0.28, 0.38) (walker R, d95_k028), no retraining;
  none     : the first set says "none" -> the nominal policy.
Writes a routed view OUT (identification_{cap}.json with "route"; fallback sessions get "lo" 0.28 and the class label "X→대체"; the
files eval, refs.txt, broad.txt linked from RUN; ranges.txt = RUN's plus the fallback line), so that d96_report.py on OUT judges K2F:
a cap or fallback session must be non-inferior to P with its policy, a "none" session fails. The fallback is D119_FALLBACK="LO HI PREFIX"
(stage A of design 119; default "0.28 0.38 d95_k028"). Prints the route table. Host python3. Usage: d119_route.py RUN OUT"""
import json
import os
import sys
from pathlib import Path

FB = os.environ.get("D119_FALLBACK", "0.28 0.38 d95_k028").split()
FALLBACK_LO, FALLBACK_HI, FALLBACK_PRE = float(FB[0]), float(FB[1]), FB[2]
KEY = round(FALLBACK_LO - 0.0001, 4)  # design 121: own ranges.txt key


def route(s):
    a = s["A"]
    if "lo" in s:
        return "cap"
    if a["cls"] != "none" or a.get("unconfirmed"):
        return "fallback"
    return "none"


def main():
    run, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    rng = (run / "ranges.txt").read_text().splitlines()
    assert not any(abs(float(l.split()[0]) - KEY) < 1e-9 for l in rng), (rng, KEY)
    rng.append(f"{KEY:.4f} {FALLBACK_HI:.2f} {FALLBACK_PRE}")
    if (out / "ranges.txt").is_symlink():
        sys.exit(f"{out}/ranges.txt is a link (older routed view); give a fresh OUT")
    (out / "ranges.txt").write_text("\n".join(rng) + "\n")
    for f in ("eval", "refs.txt", "broad.txt"):
        if not os.path.lexists(out / f):
            os.symlink(os.path.relpath(run / f, out.resolve()), out / f)  # relative: valid inside the docker mount too
    print("|상한 · 세션|조건|첫 묶음|확인 묶음|최종 종류|경로|정책 범위|참값 포함|")
    print("|---|---|---|---|---|---|---|---|")
    count = {}
    for p in sorted(run.glob("identification_*.json")):
        cap = p.stem.split("_")[1]
        ident = json.loads(p.read_text())
        for key, s in ident.items():
            a, r = s["A"], route(s)
            s["route"] = r
            count[r] = count.get(r, 0) + 1
            first = "cap" if a.get("unconfirmed") or (a["cls"] == "cap") else a["cls"]
            if r == "fallback":
                s["lo"] = KEY
                label = "cap 미확인" if a.get("unconfirmed") else a["cls"]
                s["A"] = dict(a, cls=f"{label}→대체", lo_nofloor=FALLBACK_LO,
                              covered=bool(FALLBACK_LO - 1e-9 <= s["true"] <= FALLBACK_HI + 1e-9))
            rng = (f"U({FALLBACK_LO:.2f}, {FALLBACK_HI:.2f}) {FALLBACK_PRE}" if r == "fallback" else f"U({s['lo']:.2f}, {s['lo'] + 0.10:.2f})") if "lo" in s else "공칭"
            cov = ("예" if s["A"]["covered"] else "아니오") if "lo" in s else "–"
            print(f"|{cap} · {key}|{s['cond']}|{first}|{a.get('confirm') or '–'}|{a['cls']}|{r}|{rng}|{cov}|")
        (out / p.name).write_text(json.dumps(ident, indent=1) + "\n")
    print("\nroutes " + " ".join(f"{k} {v}" for k, v in sorted(count.items())))


if __name__ == "__main__":
    main()
