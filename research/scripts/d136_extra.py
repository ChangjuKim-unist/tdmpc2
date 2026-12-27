"""Design 136 recorded rows (no verdict).
(a) held-out nuisance: the ALL specialist ensemble d135_all against the nominal policy d119_k099 under the true all-joint K_p fault
    (K_p 0.35, 0.50, 0.75) with the design-134 held-out nuisances h1 and h2 (condition label n, names h{1,2}a{K}_{policy}_ens in
    RUN/eval/1.00/UNIT/..._n_sOFF): falls, return difference, one-sided 95 % lower bound, non-inferiority (d89_report.noninf) and the
    reference validity of the nominal (design-103 V: <= 25 falls in the 72 tests with nuisance).
(b) misrouting cost: the ALL specialist ensemble on true caps 0.30, 0.36, 0.43 (no ALL fault; nuisance n and none) at the design-132
    eval offset 75000, paired with the design-132 tests of the same seeds: against the true-size ensemble P (refs.txt + _ens3) and
    against F1 (d95_k028_ens).
Usage (simdist image): d136_extra.py RUN OFF D132_RUN"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import d79_report as R  # noqa: E402
import d89_report as N  # noqa: E402


def row(label, x, ref, extra=""):
    r = N.noninf(x, ref)
    return (f"|{label}|{r['falls'][0]} / {r['falls'][1]}|{r['mean']:+.2f}|{r['lb1']:+.2f}|{-r['ret_margin']:+.2f}|"
            f"{'예' if r['ok'] else '아니오'}|{extra}")


def main():
    run, off, d132 = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve()
    print("(a) 보류 교란에서 ALL 앙상블 대 공칭 (같은 ALL 고장, 72시험)")
    print("|교란 · K_p|낙상 (ALL 앙상블 / 공칭)|return 차이|한쪽 95% 하한|허용|비열등|공칭 참조|")
    print("|---|---:|---:|---:|---:|---|---|")
    for h in ("h1", "h2"):
        for k in ("35", "50", "75"):
            ref = R.rows_of(run, "1.00", f"{h}a{k}_d119_k099_ens", f"n_s{off}")
            x = R.rows_of(run, "1.00", f"{h}a{k}_d135_all_ens", f"n_s{off}")
            print(row(f"{h} · {k}", x, ref, f"{'유효' if R.falls(ref) <= 25 else '무효'}|"))
    refs = dict(l.split() for l in (d132 / "refs.txt").read_text().splitlines())
    print("\n(b) 참 상한에서 ALL 앙상블 (ALL 고장 없음, 설계 132 시험과 같은 시드 72시험)")
    print("|상한 · 조건|기준|낙상 (ALL 앙상블 / 기준)|return 차이|한쪽 95% 하한|허용|비열등|")
    print("|---|---|---:|---:|---:|---:|---|")
    for cap in ("0.30", "0.36", "0.43"):
        for c in "n0":
            x = R.rows_of(run, cap, "d135_all_ens", f"{c}_s75000")
            for lab, name in (("P", f"{refs[cap]}_ens3"), ("F1", "d95_k028_ens")):
                ref = R.rows_of(d132, cap, name, f"{c}_s75000")
                r = N.noninf(x, ref)
                print(f"|{cap} · {c}|{lab}|{r['falls'][0]} / {r['falls'][1]}|{r['mean']:+.2f}|{r['lb1']:+.2f}|{-r['ret_margin']:+.2f}|"
                      f"{'예' if r['ok'] else '아니오'}|")


if __name__ == "__main__":
    main()
