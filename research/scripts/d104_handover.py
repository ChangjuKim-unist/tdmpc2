"""Design 104 (registered): handover at the first walking fall. The fixed-range student ensemble walks the identification (design-102
plan: 6 logs x 10 s per speed at 0.9/1.2 m/s, model F, class setting ACCEPT 0.998, MARGIN 1.05, none only at the end). If it falls
while walking before the class rule decides, the walk stops at that fall and the planner walks the design-97 identification
(6 logs x 5 s per speed at 0.3/0.6 m/s, model main from the design-74/75 calibration walks, design-72 class thresholds) from a fresh
start; the planner's decision is final. Without a fall the student's decision is final.
Sessions: M random pairs (6 of 12 student logs, 6 of 12 planner logs) per leg fault (FL, RR K_p 0) and condition, rng 104.
Measures per leg and condition: handover share, final class, walking falls before the final decision (student part + planner part),
settling falls, walking seconds to the decision. Baselines (recorded only): student only (design-102 rule over the whole walk) and
planner only. H1 from the design-102 stage-B and design-103 sessions (their identification logs and scores: a walking fall before
the class decision = handover) and the design-102 fault-free student logs (M random 6-log sets).
Criteria: H1 handover in <= 1 of the cap sessions and in <= 1 % of fault-free sets per condition; H2 mean walking falls before the
final decision <= 3 per session for every leg and condition; H3 final class = the true leg in >= 95 % and "cap" in <= 1 % of
sessions for every leg and condition. Pass = H1, H2, H3.
Test only: D104_PREFIX="sFL0=legFL0,..." maps log prefixes. Usage (simdist image): d104_handover.py STUDENT.npz PLANNER.npz FREE102.npz D102_RUN D103_RUN [M]"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d90_lib as L  # noqa: E402
from d90_lib import Scores  # noqa: E402
from d102_dev import SLOTS, Steps  # noqa: E402

STUDENT = (0.998, 1.05, 10 ** 9)
PLANNER = (L.ACCEPT, L.MARGIN, L.MIN_NONE)  # design 72 (0.98, 1.05, 250)
TS, TP = 10, 5


def curve(F, names, T):
    """Cumulative walking and settling falls at each scored tick of the concatenated walk, and the totals."""
    w, s, ow, os_ = [], [], 0, 0
    for n in names:
        for sp in SLOTS:
            m = F.ticks(n, sp, T)
            t = F.z[f"{n}/{sp}/tick"][m]
            if len(t):
                w.append(F.z[f"{n}/{sp}/fall"][t + 1] + ow)
                s.append(F.z[f"{n}/{sp}/setfall"][t + 1] + os_)
            _, _, a, b = F.cut(n, sp, T)
            ow, os_ = ow + a, os_ + b
    return np.concatenate(w), np.concatenate(s), ow, os_


def decide_at(S, st, accept, margin, min_none):
    """(class, scored-row index of the decision or None when the rule runs to the end)."""
    b, r, mg, n = st
    fault = (b != S.none) & (r < accept) & (n >= L.MIN_FAULT) & (mg >= margin)
    stop_none = (n >= min_none) & (r >= accept)
    kf = int(np.argmax(fault)) if fault.any() else len(b)
    kn = int(np.argmax(stop_none)) if stop_none.any() else len(b)
    if kf < kn:
        return S.fam[b[kf]], int(n[kf]) - 1
    if kn < kf:
        return "none", int(n[kn]) - 1
    return (S.fam[b[-1]] if b[-1] != S.none and r[-1] < accept else "none"), None


def walk(S, F, names, T, setting):
    """One walker's sequential identification: (class, walking falls, settling falls, walking s, first-fall row, decision row)."""
    k, i = decide_at(S, S.run(names, T), *setting)
    w, s, ow, os_ = curve(F, names, T)
    first = int(np.argmax(w >= 1)) if (w >= 1).any() else None
    return k, w, s, ow, os_, first, i


def main():
    FS, FP, FF = Scores(sys.argv[1]), Scores(sys.argv[2]), Scores(sys.argv[3])
    d102, d103 = Path(sys.argv[4]), Path(sys.argv[5])
    M = int(sys.argv[6]) if len(sys.argv) > 6 else 2000
    SS, SP, SF = Steps(FS), Steps(FP), Steps(FF)

    remap = dict(kv.split("=") for kv in filter(None, os.environ.get("D104_PREFIX", "").split(",")))  # test only

    def logs(F, prefix, cond):
        prefix = remap.get(prefix, prefix)
        Lg = sorted(n for n in F.logs if n.startswith(f"{prefix}_{cond}_"))
        assert len(Lg) >= 12, (prefix, cond, len(Lg))
        return Lg

    # ---- H1 ----
    sess, ho_cap = 0, []
    for run in (d102, d103):
        Z = Scores(str(run / "scores.npz"))
        SZ = Steps(Z)
        for f in sorted(glob.glob(str(run / "identification_*.json"))):
            for k, s in json.load(open(f)).items():
                names = list(s["ident_logs"])
                cls_, _, _, _, _, first, i = walk(SZ, Z, names, TS, STUDENT)
                sess += 1
                if first is not None and (i is None or first <= i):
                    ho_cap.append((run.name, s["true"], k, cls_))
    print(f"H1 · 상한 세션 {sess}개 중 판정 전에 걷기 낙상이 있어 넘겨질 세션 {len(ho_cap)}개 {ho_cap}")
    rng = np.random.default_rng(104)
    free_ok = True
    for c in "n0":
        Lg = logs(FF, "none", c)
        ho = sum(curve(FF, list(rng.choice(Lg, 6, replace=False)), TS)[2] > 0 for _ in range(M))
        free_ok = free_ok and ho <= 0.01 * M
        print(f"H1 · 고장 없음 {c}: 넘겨진 묶음 {100 * ho / M:.1f}%")
    h1 = len(ho_cap) <= 1 and free_ok

    # ---- H2, H3 ----
    h2 = h3 = True
    print("\n|다리 · 조건|넘김|최종 판정|판정 전 걷기 낙상 평균 [최대]|학생 몫 · planner 몫|안정화 낙상 평균|판정까지 걷기 초 (중앙값)|"
          "학생만: 판정 · 낙상|planner만: 판정 · 낙상|")
    print("|---|---:|---|---:|---:|---:|---:|---|---|")
    for leg in ("FL", "RR"):
        for c in "n0":
            ls_, lp = logs(FS, f"s{leg}0", c), logs(FP, f"p{leg}0", c)
            out, fw, fws, fwp, fs, secs, so, sof, po, pof = {}, [], [], [], [], [], {}, [], {}, []
            ho = 0
            for _ in range(M):
                ns, npl = list(rng.choice(ls_, 6, replace=False)), list(rng.choice(lp, 6, replace=False))
                k, w, s, ow, os_, first, i = walk(SS, FS, ns, TS, STUDENT)
                so[k] = so.get(k, 0) + 1
                sof.append(int(w[i]) if i is not None else ow)
                kp, wp, sp_, owp, osp, _, ip = walk(SP, FP, npl, TP, PLANNER)
                po[kp] = po.get(kp, 0) + 1
                pp = int(wp[ip]) if ip is not None else owp
                pof.append(pp)
                if first is None or (i is not None and i < first):  # the student decides before any walking fall
                    final, a, bb = k, (int(w[i]) if i is not None else ow), 0
                    st = int(s[i]) if i is not None else os_
                    t = ((i + 1) if i is not None else len(w)) / 50
                else:
                    ho += 1
                    final, a, bb = kp, int(w[first]), pp
                    st = int(s[first]) + (int(sp_[ip]) if ip is not None else osp)
                    t = (first + 1 + ((ip + 1) if ip is not None else len(wp))) / 50
                out[final] = out.get(final, 0) + 1
                fw.append(a + bb); fws.append(a); fwp.append(bb); fs.append(st); secs.append(t)
            right = out.get(leg, 0) / M
            capr = out.get("cap", 0) / M
            h2 = h2 and np.mean(fw) <= 3
            h3 = h3 and right >= 0.95 and capr <= 0.01

            def dist(d):
                return ", ".join(f"{k} {100 * v / M:.0f}%" for k, v in sorted(d.items(), key=lambda x: -x[1]))
            print(f"|{leg} K_p 0 · {c}|{100 * ho / M:.0f}%|{dist(out)}|{np.mean(fw):.1f} [{max(fw)}]|{np.mean(fws):.1f} · {np.mean(fwp):.1f}|"
                  f"{np.mean(fs):.1f}|{np.median(secs):.1f}|{dist(so)} · {np.mean(sof):.1f}|{dist(po)} · {np.mean(pof):.1f}|")
    print(f"\nH1 {'만족' if h1 else '불만족'} · H2 {'만족' if h2 else '불만족'} · H3 {'만족' if h3 else '불만족'}")
    print(f"VERDICT {'PASS' if h1 and h2 and h3 else 'FAIL'}")


if __name__ == "__main__":
    main()
