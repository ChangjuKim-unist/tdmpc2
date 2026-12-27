"""Design 127: guarded-fallback routing for a design-117-form run (identification_{cap}.json, d117_identify.py). Per session
(replicate A), the same route rule as design 124:
  cap   : a confirmed cap decision (top-level "lo") whose read size c is above 0.30 -> the identified range ensemble (design 117);
  guard : a confirmed cap with read size c <= 0.30, or any other fault outcome (first set ALL or a leg, or a first-set "cap" the second
          set did not confirm) -> the guarded fallback G (d127_g: F1 = fixed U(0.28, 0.38) until the session's first walking fall,
          then L = U(0.28, 0.32); built by d127_guard.py);
  none  : the first set says "none" -> the nominal policy.
Writes a routed view OUT as d124_route.py: guard sessions get "lo" = KEY (0.2797; d96_report.py shows it as U(0.28, 0.38), F1's
range), class label "X→G", "covered" = the true cap inside [0.28, 0.38]; eval, refs.txt, broad.txt linked from RUN; ranges.txt = RUN's
plus the G line. Prints the route table and the route counts. Design 128: D127_G = the G prefix (default d127_g).
Design 135: D135_ALL_NOMINAL=1 (default off) routes a first-set ALL decision whose read size c is above 0.30 to the nominal policy
(route "nominal", no range); ALL with c <= 0.30 stays guard (the same size boundary as confirmed caps).
Design 136: D136_ALL_ENS=1 (default off; takes precedence over D135_ALL_NOMINAL) routes the same sessions (first-set ALL, c > 0.30) to
the ALL specialist ensemble d135_all (route "allens", no range; all-joint K_p scale U(0.30, 0.80) at the nominal cap).
Host python3. Usage: d127_route.py RUN OUT"""
import json
import os
import sys
from pathlib import Path

KEY, PRE, LO, HI = 0.2797, os.environ.get("D127_G", "d127_g"), 0.28, 0.38


ALL_NOMINAL = os.environ.get("D135_ALL_NOMINAL", "") == "1"  # design 135
ALL_ENS = os.environ.get("D136_ALL_ENS", "") == "1"  # design 136


def route(s):
    a = s["A"]
    if "lo" in s:
        return "cap" if a["c"] > 0.30 + 1e-9 else "guard"
    if ALL_ENS and a["cls"] == "ALL" and a["c"] > 0.30 + 1e-9:  # design 136: ALL with read size above 0.30 -> ALL specialist
        return "allens"
    if ALL_NOMINAL and a["cls"] == "ALL" and a["c"] > 0.30 + 1e-9:  # design 135: ALL with read size above 0.30 -> nominal
        return "nominal"
    if a["cls"] != "none" or a.get("unconfirmed"):
        return "guard"
    return "none"


def main():
    run, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    rng = (run / "ranges.txt").read_text().splitlines()
    assert not any(abs(float(l.split()[0]) - KEY) < 1e-9 for l in rng), (rng, KEY)
    rng.append(f"{KEY:.4f} {HI:.2f} {PRE}")
    if (out / "ranges.txt").is_symlink():
        sys.exit(f"{out}/ranges.txt is a link; give a fresh OUT")
    (out / "ranges.txt").write_text("\n".join(rng) + "\n")
    for f in ("eval", "refs.txt", "broad.txt"):
        if not os.path.lexists(out / f):
            os.symlink(os.path.relpath(run / f, out), out / f)
    print("|상한 · 세션|조건|첫 묶음|확인 묶음|최종 종류|읽은 크기 c|경로|정책|참값 포함|")
    print("|---|---|---|---|---|---:|---|---|---|")
    count = {}
    for p in sorted(run.glob("identification_*.json")):
        cap = p.stem.split("_")[1]
        ident = json.loads(p.read_text())
        for key, s in ident.items():
            a, r = s["A"], route(s)
            s["route"] = r
            first = "cap" if a.get("unconfirmed") or (a["cls"] == "cap") else a["cls"]
            if r == "guard":
                s["lo"] = KEY
                label = "cap 미확인" if a.get("unconfirmed") else a["cls"]
                s["A"] = dict(a, cls=f"{label}→G", lo_nofloor=KEY, covered=bool(LO - 1e-9 <= s["true"] <= HI + 1e-9))
                pol = "G (F1 → 첫 낙상 뒤 L)"
            else:
                pol = f"U({s['lo']:.2f}, {s['lo'] + 0.10:.2f})" if "lo" in s else ("ALL 앙상블 d135_all" if r == "allens" else "공칭")
            count[r] = count.get(r, 0) + 1
            cov = ("예" if s["A"]["covered"] else "아니오") if "lo" in s else "–"
            print(f"|{cap} · {key}|{s['cond']}|{first}|{a.get('confirm') or '–'}|{s['A']['cls']}|{a['c']:.2f}|{r}|{pol}|{cov}|")
        (out / p.name).write_text(json.dumps(ident, indent=1) + "\n")
    print("\nroutes " + " ".join(f"{k} {v}" for k, v in sorted(count.items())))


if __name__ == "__main__":
    main()
