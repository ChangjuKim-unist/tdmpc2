"""Design 134 (registered) criterion K2A: true all-joint K_p fault sessions (ALL K_p k, cap 1.0). Each session's routed policy
against the nominal policy (d119_k099, U(0.99, 1.00), what an unadapted robot runs) under the same ALL fault, the same eval seeds and
the same condition. Routes come from d127_route.py (RUN/routed/identification_a{K}.json: none -> nominal itself, cap -> the range
ensemble U(lo, lo + 0.10), guard -> G = d128_g built by d127_guard.py from F1 and L) and from the leg decision of d134_integrate.py
(D134_SESSIONS_OUT json: a fired session goes to a leg teacher, which K2A counts as not met). Non-inferiority = d89_report.noninf
(falls <= ref + max(5, ceil(0.25 ref)); one-sided 95 % lower bound of the return difference >= -10 % of the reference mean).
Evaluation names: a{K}_{policy}_ens in RUN/eval/1.00/UNIT/..._{cond}_s{OFF} (evaluated with D134_LEG=ALL:0.{K}).
Modes:
  jobs RUN OFF NUI K : prints the d84_job.sh lines of the cap-routed ranges of the a{K} sessions (both conditions, 6 units);
  report RUN OFF SESSIONS.json : K2A table, recorded rows (F1, L, G against nominal per cell), "K2A met" / "K2A not met".
Design 135: route "nominal" (D135_ALL_NOMINAL in d127_route.py) = the nominal policy; D135_EXTRA = prefixes of recorded arms
(a{K}_{prefix}_ens) added to the fixed-policy table.
Host python3 for jobs; simdist image (numpy) for report."""
import json
import os
import sys
from pathlib import Path

UNITS = range(6)


def pre_of(routed):
    return {round(float(l.split()[0]), 4): l.split()[2] for l in (routed / "ranges.txt").read_text().splitlines() if l.strip()}


def policy(s, pre, k):
    r = s["route"]
    if r in ("none", "nominal"):  # design 135: ALL with c > 0.30 -> nominal
        return f"a{k}_d119_k099_ens"
    if r == "guard":
        return f"a{k}_d128_g_ens"
    return f"a{k}_{pre[round(s['lo'], 4)]}_ens"


def jobs(run, off, nui, k):
    routed = run / "routed"
    pre = pre_of(routed)
    need = sorted({pre[round(s["lo"], 4)] for s in json.loads((routed / f"identification_a{k}.json").read_text()).values()
                   if s["route"] == "cap"})
    for p in need:
        for c in "n0":
            for u in UNITS:
                print(f"scripts/d84_job.sh D84_MEMBERS={','.join(f'{p}_p{j}' for j in range(1, 5))} D66_NUISANCE={nui} a{k}_{p}_ens {c} 1.00 {u} {off}")


def report(run, off, fired_path):
    sys.path.insert(0, str(Path(__file__).parent))
    import d79_report as R
    import d89_report as N
    fired = json.loads(Path(fired_path).read_text())
    routed = run / "routed"
    pre = pre_of(routed)
    ok_all, n = True, 0
    print("|세션|조건|다리 판정|경로|정책|낙상 (정책 / 공칭)|return 차이|한쪽 95% 하한|허용|비열등|")
    print("|---|---|---|---|---|---:|---:|---:|---:|---|")
    for p in sorted(routed.glob("identification_a*.json")):
        k = p.stem.split("_a")[1]
        for key, s in json.loads(p.read_text()).items():
            n += 1
            c = s["cond"]
            leg = fired.get(f"identification_a{k} · {key}")
            ref = R.rows_of(run, "1.00", f"a{k}_d119_k099_ens", f"{c}_s{off}")
            if leg:
                ok_all = False
                print(f"|a{k} · {key}|{c}|{leg}|다리 선생|–|–|–|–|–|아니오 (다리 경로)|")
                continue
            name = policy(s, pre, k)
            x = R.rows_of(run, "1.00", name, f"{c}_s{off}")
            r = N.noninf(x, ref)
            ok_all &= r["ok"]
            print(f"|a{k} · {key}|{c}|없음|{s['route']}|{name}|{r['falls'][0]} / {r['falls'][1]}|{r['mean']:+.2f}|{r['lb1']:+.2f}|"
                  f"{-r['ret_margin']:+.2f}|{'예' if r['ok'] else '아니오'}|")
    print("\n적기만 함 · 칸마다 고정 정책 대 공칭 (같은 ALL 고장)")
    print("|칸|정책|낙상 (정책 / 공칭)|return 차이|한쪽 95% 하한|허용|비열등|")
    print("|---|---|---:|---:|---:|---:|---|")
    for p in sorted(routed.glob("identification_a*.json")):
        k = p.stem.split("_a")[1]
        for c in "n0":
            ref = R.rows_of(run, "1.00", f"a{k}_d119_k099_ens", f"{c}_s{off}")
            extra = tuple(f"a{k}_{p}_ens" for p in os.environ.get("D135_EXTRA", "").split())  # design 135: recorded arms
            for name in (f"a{k}_d95_k028_ens", f"a{k}_d122_t030_ens", f"a{k}_d128_g_ens") + extra:
                r = N.noninf(R.rows_of(run, "1.00", name, f"{c}_s{off}"), ref)
                print(f"|ALL {k} · {c}|{name}|{r['falls'][0]} / {r['falls'][1]}|{r['mean']:+.2f}|{r['lb1']:+.2f}|{-r['ret_margin']:+.2f}|"
                      f"{'예' if r['ok'] else '아니오'}|")
    print(f"\nK2A {'met' if ok_all else 'not met'} ({n} sessions)")


def main():
    mode, run, off = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3]
    if mode == "jobs":
        jobs(run, off, sys.argv[4], sys.argv[5])
    elif mode == "report":
        report(run, off, sys.argv[4])
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
