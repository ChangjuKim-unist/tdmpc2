"""Design 138 (registered): the paralysed leg decided from the zero-action stand interval before the walk (stand probe).
Every slot starts with a settling interval (observations.npz "settling", zero action, the joint PD holds the default pose; 25 control
ticks = 0.5 s unless the robot falls first). A leg with K_p 0 cannot hold its pose, so its joints leave the default pose.
Feature of one log (slot s03, episode 0, the settling rows only, i.e. before the first walking tick): for each leg (FR, FL, RR, RL;
joint order of physics.npz) D_leg = mean over the last ceil(n/2) of the n settling rows of the L2 norm of the leg's three joint_pos
values (proprio 9:21 = q - default pose, rad). Rule P(ta, tr): b = argmax D; fire if D_b >= ta and D_b / (second largest D) >= tr;
decision = leg b, made at the end of the settling interval (before any walking row), so a right decision hands the whole walk to that
leg's teacher (switch rows 0 0).
Modes (simdist image):
  extract OUT.json ROOT:GLOB[,GLOB...] [ROOT:GLOB ...] : features of every matching log directory (name -> D, n, settling falls);
  dev FEATS.json[,FEATS2.json ...] : grid ta {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0} x tr {1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0};
       cells = (name prefix, condition), the condition relabelled by D137_SEED_TAGS (d112_trigger.seed_tags); constraints: leg
       decisions <= 1 % of the logs of every non-leg cell, right leg >= 95 % of the logs of every leg cell; key: higher minimum
       right share, lower maximum false share, larger tr, larger ta. Prints SELECTED ta tr or SELECTED NONE;
  test "ta tr" FEATS.json SWITCH.txt : L2 (right leg per leg cell >= 95 %), L3 (leg decisions per non-leg cell <= 1 %), L1
       (walking falls before the decision: none by construction; the settling falls of episode 0 recorded), the table, and
       SWITCH.txt lines "NAME LEG 0 0" for every right decision (d112_switch_job.sh: the teacher walks both slots from the start)."""
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
LEGS = ("FR", "FL", "RR", "RL")
TA = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
TR = (1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
LIMIT, RIGHT = 0.01, 0.95


def feature(logdir, slot="s03"):
    o = np.load(Path(logdir) / slot / "observations.npz")
    s = o["settling"] & (o["episode"] == o["episode"][0])
    first_walk = int(np.argmax(~s)) if (~s).any() else len(s)
    rows = np.nonzero(s[:first_walk])[0]
    n = len(rows)
    assert n > 0, logdir
    q = o["proprio"][rows][:, 9:21].reshape(n, 4, 3)
    tail = q[n - math.ceil(n / 2):]
    D = np.linalg.norm(tail, axis=2).mean(0)
    fell = bool(o["fall_after"][rows[-1]]) if "fall_after" in o.files else None
    P = tail.mean(0)  # design 139: the mean pose (4 legs x 3 joints, rad) of the same rows
    return dict(D=[float(x) for x in D], n=int(n), fell=fell, P=P.round(6).tolist())


def decide(f, ta, tr):
    D = np.array(f["D"])
    b = int(D.argmax())
    second = float(np.sort(D)[-2])
    if D[b] >= ta and D[b] >= tr * max(second, 1e-9):
        return LEGS[b]
    return None


def load(paths):
    out = {}
    for p in paths.split(","):
        out.update(json.loads(Path(p).read_text()))
    return out


def cells(feats):
    from d112_trigger import seed_tags
    tags = seed_tags()
    g = {}
    for n in feats:
        c = n.split("_")[1]
        for lo, hi, t in tags:
            if lo <= int(n.split("_")[-1]) <= hi:
                c = t
        g.setdefault((n.split("_")[0], c), []).append(n)
    return {k: sorted(v) for k, v in sorted(g.items())}


def is_leg(k):
    return k[0].startswith("leg")


def scores(feats, G, ta, tr):
    right = {k: float(np.mean([decide(feats[n], ta, tr) == k[0][3:5] for n in v])) for k, v in G.items() if is_leg(k)}
    false = {k: float(np.mean([decide(feats[n], ta, tr) is not None for n in v])) for k, v in G.items() if not is_leg(k)}
    return right, false


def dev(paths):
    feats = load(paths)
    G = cells(feats)
    print("개발 로그:", ", ".join(f"{k[0]}·{k[1]} {len(v)}" for k, v in G.items()))
    print("|ta · tr|맞는 다리 칸 최소|다리 판정 (다리 아닌 칸 최대)|제약|")
    print("|---|---:|---:|---|")
    best = None
    for ta in TA:
        for tr in TR:
            right, false = scores(feats, G, ta, tr)
            rmin, fmax = min(right.values()), max(false.values())
            ok = rmin >= RIGHT and fmax <= LIMIT
            print(f"|{ta} · {tr}|{rmin:.0%}|{fmax:.1%}|{'만족' if ok else '불만족'}|")
            if ok:
                key = (-rmin, fmax, -tr, -ta)
                if best is None or key < best[0]:
                    best = (key, (ta, tr))
    if best is None:
        print("\nSELECTED NONE")
        return
    ta, tr = best[1]
    print(f"\n고른 설정 ta {ta} · tr {tr}")
    table(feats, G, ta, tr)
    print(f"SELECTED {ta} {tr}")


def table(feats, G, ta, tr):
    print("|칸|로그|맞는 다리|틀린 다리|판정 없음|다리 판정|정지 구간이 낙상으로 끝난 로그|D 최대 다리 중앙값 (rad)|")
    print("|---|---:|---:|---|---:|---:|---:|---:|")
    for k, v in G.items():
        d = [decide(feats[n], ta, tr) for n in v]
        fell = np.mean([bool(feats[n]["fell"]) for n in v])
        dm = float(np.median([max(feats[n]["D"]) for n in v]))
        if is_leg(k):
            wrong = [x for x in d if x is not None and x != k[0][3:5]]
            u, c = np.unique(wrong, return_counts=True) if wrong else ([], [])
            print(f"|{k[0]} · {k[1]}|{len(v)}|{np.mean([x == k[0][3:5] for x in d]):.0%}|"
                  f"{', '.join(f'{a} {b}' for a, b in zip(u, c)) or '-'}|{np.mean([x is None for x in d]):.0%}|–|{fell:.0%}|{dm:.2f}|")
        else:
            print(f"|{k[0]} · {k[1]}|{len(v)}|–|–|–|{np.mean([x is not None for x in d]):.1%}|{fell:.0%}|{dm:.2f}|")
    print()


def test(setting, paths, switch_path):
    ta, tr = (float(x) for x in setting.split())
    feats = load(paths)
    G = cells(feats)
    print(f"설정 ta {ta} · tr {tr} (서기 판정, 첫 정지 구간)")
    table(feats, G, ta, tr)
    right, false = scores(feats, G, ta, tr)
    l2 = all(v >= RIGHT for v in right.values()) and len(right) > 0
    l3 = all(v <= LIMIT for v in false.values())
    lines = []
    for k, v in G.items():
        if is_leg(k):
            lines += [f"{n} {k[0][3:5]} 0 0" for n in v if decide(feats[n], ta, tr) == k[0][3:5]]
    Path(switch_path).write_text("".join(x + "\n" for x in lines))
    print("L1 만족 (판정이 걷기 전이라 판정 전 걷기 낙상 0; 정지 구간 낙상은 위 표) · "
          f"L2 {'만족' if l2 else '불만족'} · L3 {'만족' if l3 else '불만족'}")


def extract(out, specs):
    feats = {}
    for spec in specs:
        root, pats = spec.split(":", 1)
        for pat in pats.split(","):
            for d in sorted(glob.glob(os.path.join(root, pat))):
                if os.path.isfile(os.path.join(d, "finished.txt")):
                    name = os.path.basename(d)
                    assert name not in feats, name
                    feats[name] = feature(d)
    Path(out).write_text(json.dumps(feats) + "\n")
    print(f"features of {len(feats)} logs -> {out}")


def main():
    mode = sys.argv[1]
    if mode == "extract":
        extract(sys.argv[2], sys.argv[3:])
    elif mode == "dev":
        dev(sys.argv[2])
    elif mode == "test":
        test(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
