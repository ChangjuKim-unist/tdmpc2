"""Design 140 harness checks (host python3.6, no numpy), run in a condition root.
  logs NAME : every log under logs/ is one of the registered names of the condition; its truth.txt has the registered cap, K_p fault,
              the condition's nuisance (or none), the seed of its name, 10 s, and the re-stand word; every first-set log exists.
  evals NAME OFF : every planner_eval.json under eval/ with offset OFF has the nuisance of the condition, the cell's cap and K_p fault,
              the re-stand flag, 12 rows, and (teachers) the acting check; its eval name starts with a registered cell.
Design 142 (two jobs per GPU): both modes also fail on an Isaac PhysX GPU error ("fail to launch", "Cuda context manager error") in
the run log of a log slot (s03, s06) or of an evaluation (run*.log); with none (designs 140, 141) the output is unchanged.
Prints "CHECK ok ..." or "CHECK FAIL ..." (exit 1)."""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d140_lib as L  # noqa: E402


def parse_nui(s):
    out = {}
    for kv in filter(None, s.split(",")):
        k, v = kv.split("=")
        out[k] = float(v)
    return out


PHYSX = re.compile("fail to launch|Cuda context manager error")


def physx(paths):  # design 142
    return [p for p in paths if PHYSX.search(open(p, encoding="utf-8", errors="replace").read())]


def main():
    mode, name = sys.argv[1], sys.argv[2]
    i, (cname, nui, letter, cset, cal) = L.cond(name)
    bad = []
    if mode == "logs":
        expect = {}
        for f, (cell, ipre, true, kp, opre) in enumerate(L.FAULTS):
            first, second, offs = L.names(i, letter, f)
            for n in first + second:
                expect[n] = (L.cap_of(true, kp), L.kp_arg(kp))
            for n in offs:
                expect[n] = (L.KNOWN, L.kp_arg(kp))
            for n in first:
                if not os.path.isfile("logs/%s/finished.txt" % n):
                    bad.append("missing first-set log %s" % n)
        n_ok = 0
        for d in sorted(glob.glob("logs/*")):
            n = os.path.basename(d)
            if n not in expect:
                bad.append("unregistered log %s" % n)
                continue
            t = open(os.path.join(d, "truth.txt"), encoding="utf-8").read().split()
            cap, kp = expect[n]
            ok = (abs(float(t[0]) - cap) < 1e-9 and t[1] == kp and t[2] == (nui or "none") and t[3] == n.split("_")[-1]
                  and t[4] == str(L.TI) and t[-1] == "restand" and "vary" in t)
            if not ok:
                bad.append("truth %s: %s" % (n, " ".join(t)))
            n_ok += ok
        bad += ["PhysX GPU error in %s" % p for p in physx(sorted(glob.glob("logs/*/s0[36]/run.log")))]  # design 142
        msg = "%d logs" % n_ok
    elif mode == "evals":
        off = sys.argv[3]
        want = parse_nui(nui)
        cells = {c[0]: c for c in L.FAULTS}
        n_ok = 0
        for p in sorted(glob.glob("eval/*/*/*_s%s/planner_eval.json" % off)):
            ev = os.path.basename(os.path.dirname(p))
            cell = ev.split("-")[0]
            if cell not in cells:
                bad.append("unregistered eval %s" % p)
                continue
            _, ipre, true, kp, opre = cells[cell]
            d = json.load(open(p, encoding="utf-8"))
            pr = d["protocol"]
            got = pr.get("nuisance") or {}
            if want:
                nu_ok = (abs(float(got.get("friction", -1)) - want["friction"]) < 1e-9 and abs(float(got.get("add_mass", -99)) - want["add_mass"]) < 1e-9
                         and abs(float(got.get("act_delay_steps", 0) or 0) + float(got.get("act_delay_frac", 0) or 0) - want["delay"]) < 1e-9)
            else:
                nu_ok = not got
            ok = (nu_ok and abs(float(pr["actual_cap"]) - L.cap_of(true, kp)) < 1e-9 and pr.get("leg_fault", "-") == kp
                  and pr.get("restand") is True and len(d["rows"]) == 12 and p.split("/")[1] == "%.2f" % L.cap_of(true, kp))
            if "teacher" in pr:
                ok = ok and pr["teacher"]["acting"] and ev.split("-", 1)[1].startswith("teacher_")
            if not ok:
                bad.append("eval %s: nuisance %s cap %s leg %s restand %s rows %d" % (p, got, pr["actual_cap"], pr.get("leg_fault"), pr.get("restand"),
                                                                                   len(d["rows"])))
            n_ok += ok
        bad += ["PhysX GPU error in %s" % p for p in physx(sorted(glob.glob("eval/*/*/*_s%s/run*.log" % off)))]  # design 142
        msg = "%d evaluations" % n_ok
    else:
        raise SystemExit("unknown mode %s" % mode)
    if bad:
        print("CHECK FAIL %s %s: %d problems" % (mode, name, len(bad)))
        for b in bad[:20]:
            print("  " + b)
        sys.exit(1)
    print("CHECK ok %s %s: %s" % (mode, name, msg))


if __name__ == "__main__":
    main()
