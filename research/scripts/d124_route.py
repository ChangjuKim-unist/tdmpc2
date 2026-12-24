"""Design 124: nuisance-matched lowest-cap specialist routing for a design-117-form run (identification_{cap}.json, d117_identify.py).
Per session (replicate A):
  cap   : a confirmed cap decision (top-level "lo") whose read size c is above 0.30 -> the identified range ensemble (design 117);
  spec  : a confirmed cap with read size c <= 0.30, or any other fault outcome (first set ALL or a leg, or a first-set "cap" the second
          set did not confirm) -> a U(0.28, 0.32) specialist chosen by the nuisance class of the session's offset walk (known cap
          0.36): heavy if A.offset >= OFF_T (0.105) -> H (d124_h030, heavy-nuisance DR), else light -> L (d122_t030, design-98 recipe);
  none  : the first set says "none" -> the nominal policy.
Writes a routed view OUT as d121_route.py: specialist sessions get "lo" = their own ranges.txt key (H 0.2798, L 0.2799; the range shown
and "covered" use U(0.28, 0.32)), class label "X→H|L"; eval, refs.txt, broad.txt linked from RUN; ranges.txt = RUN's plus the two
specialist lines. Prints the route table, the route counts and the nuisance-class table (offset class against the true condition).
Design 126: D124_H = the H prefix (default d124_h030). Host python3. Usage: d124_route.py RUN OUT"""
import json
import os
import sys
from pathlib import Path

OFF_T = 0.105
LO, HI = 0.28, 0.32
SPEC = {"H": (0.2798, os.environ.get("D124_H", "d124_h030")), "L": (0.2799, "d122_t030")}


def route(s):
    a = s["A"]
    if "lo" in s:
        return "cap" if a["c"] > 0.30 + 1e-9 else "spec"
    if a["cls"] != "none" or a.get("unconfirmed"):
        return "spec"
    return "none"


def main():
    run, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    rng = (run / "ranges.txt").read_text().splitlines()
    for key, pre in SPEC.values():
        assert not any(abs(float(l.split()[0]) - key) < 1e-9 for l in rng), (rng, key)
        rng.append(f"{key:.4f} {HI:.2f} {pre}")
    if (out / "ranges.txt").is_symlink():
        sys.exit(f"{out}/ranges.txt is a link; give a fresh OUT")
    (out / "ranges.txt").write_text("\n".join(rng) + "\n")
    for f in ("eval", "refs.txt", "broad.txt"):
        if not os.path.lexists(out / f):
            os.symlink(os.path.relpath(run / f, out), out / f)
    print("|상한 · 세션|조건|첫 묶음|확인 묶음|최종 종류|읽은 크기 c|오프셋 (교란 종류)|경로|정책 범위|참값 포함|")
    print("|---|---|---|---|---|---:|---:|---|---|---|")
    count, nui = {}, {}
    for p in sorted(run.glob("identification_*.json")):
        cap = p.stem.split("_")[1]
        ident = json.loads(p.read_text())
        for key, s in ident.items():
            a, r = s["A"], route(s)
            heavy = a["offset"] >= OFF_T - 1e-9
            nui[(s["cond"], heavy)] = nui.get((s["cond"], heavy), 0) + 1
            s["route"] = r
            first = "cap" if a.get("unconfirmed") or (a["cls"] == "cap") else a["cls"]
            if r == "spec":
                which = "H" if heavy else "L"
                s["route"] = f"spec_{which}"
                s["lo"] = SPEC[which][0]
                label = "cap 미확인" if a.get("unconfirmed") else a["cls"]
                s["A"] = dict(a, cls=f"{label}→{which}", lo_nofloor=SPEC[which][0],
                              covered=bool(LO - 1e-9 <= s["true"] <= HI + 1e-9))
            count[s["route"]] = count.get(s["route"], 0) + 1
            if s["route"].startswith("spec"):
                rr = f"U({LO:.2f}, {HI:.2f}) {SPEC[s['route'][-1]][1]}"
            else:
                rr = f"U({s['lo']:.2f}, {s['lo'] + 0.10:.2f})" if "lo" in s else "공칭"
            cov = ("예" if s["A"]["covered"] else "아니오") if "lo" in s else "–"
            print(f"|{cap} · {key}|{s['cond']}|{first}|{a.get('confirm') or '–'}|{s['A']['cls']}|{a['c']:.2f}|{a['offset']:.2f} "
                  f"({'무거움' if heavy else '가벼움'})|{s['route']}|{rr}|{cov}|")
        (out / p.name).write_text(json.dumps(ident, indent=1) + "\n")
    print("\nroutes " + " ".join(f"{k} {v}" for k, v in sorted(count.items())))
    print(f"nuisance class (offset >= {OFF_T}): " + " ".join(f"cond {c} heavy {nui.get((c, True), 0)} light {nui.get((c, False), 0)}" for c in "n0"))


if __name__ == "__main__":
    main()
