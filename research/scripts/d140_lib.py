"""Design 140 (registered): tables and job lists of the frozen end-to-end evaluation (host python3.6, no numpy).
Conditions (index i fixes the seeds): dev 0, n, h1, h2, d1, d2; test t1, t2, t3, t4, h3. Draws d1-t4 from d140_draws.py
(numpy default_rng(140)); the driver checks that the list below equals its output.
Faults (index f): none, cap 0.30/0.33/0.36/0.43, leg FR/FL/RR/RL K_p 0, ALL K_p 0.35/0.50/0.75. One session per cell: first set of 6
logs IPRE{TT}_{C}_{b + 10 + j}, second set IPRE{TT}_{C}_{b + 60 + j} and offset logs OPRE36_{C}_{b + 110 + j} (j = 1..6; the design-117
naming with k = 1), b = 140000 + 2000 (i + 1) + 150 f (design 141: D140_SEED_BASE replaces 140000; D140_ARMS limits the
fixed arms). Calibration walks of a new condition: fcal vnom/vcap40/vall75
170000 + 100 i + 1..4 / 11..14 / 21..24, leg calibration lcal{LEG}_n_170000 + 100 i + 31..38, calib nom_n_7901, cap40_n_7902,
all75_n_7703 (the names d112_extract.py reads).
Evaluation (units 0 and 1, offset OFF): arms nominal d119_k099 (4), broad d96_broad (4), oracle (none: nominal; cap: P = d98_t030 /
d95_t / d96_t036 / d96_t043 (3); leg: the leg's teacher d120_l_{LEG}_p1_028_038 iteration 7496; ALL: d135_all (4)), and the method's
routed policy (leg teacher, identified range (4), G = d128_g from F1 d95_k028 (4) and L d122_t030_p4-7, nominal, ALL ensemble).
Usage: d140_lib.py cond NAME | idargs NAME | calib NAME WALKER | phase1 NAME WALKER | phase2 NAME WALKER SESSIONS.json |
    needed NAME SESSIONS.json | fixed NAME OFF D20 | method NAME OFF D20 SESSIONS.json"""
import json
import os
import sys

CONDS = [  # name, d66 nuisance (empty = none), log condition letter, set, calibration
    ("0", "", "0", "dev", "std"),
    ("n", "friction=0.5,add_mass=1.5,delay=1", "n", "dev", "std"),
    ("h1", "friction=0.8,add_mass=2.5,delay=0.5", "n", "dev", "d134h1"),
    ("h2", "friction=0.4,add_mass=-0.5,delay=1", "n", "dev", "d134h2"),
    ("d1", "friction=0.80,add_mass=1.5,delay=0", "n", "dev", "new"),
    ("d2", "friction=0.53,add_mass=1.4,delay=0", "n", "dev", "new"),
    ("t1", "friction=0.68,add_mass=-0.1,delay=1", "n", "test", "new"),
    ("t2", "friction=0.99,add_mass=-0.6,delay=0", "n", "test", "new"),
    ("t3", "friction=0.42,add_mass=0.6,delay=0", "n", "test", "new"),
    ("t4", "friction=0.47,add_mass=-0.6,delay=1", "n", "test", "new"),
    ("h3", "friction=1.0,add_mass=1.0,delay=0", "n", "test", "new"),
]
FAULTS = [  # cell, log prefix IPRE, true size (name digits), K_p fault, offset prefix OPRE
    ("none", "none", 1.00, "-", "noneo"),
    ("pcap30", "pcap", 0.30, "-", "pcap"),
    ("pcap33", "pcap", 0.33, "-", "pcap"),
    ("pcap36", "pcap", 0.36, "-", "pcap"),
    ("pcap43", "pcap", 0.43, "-", "pcap"),
    ("legFR0", "legFR", 0.00, "FR:0", "legFR00o"),
    ("legFL0", "legFL", 0.00, "FL:0", "legFL00o"),
    ("legRR0", "legRR", 0.00, "RR:0", "legRR00o"),
    ("legRL0", "legRL", 0.00, "RL:0", "legRL00o"),
    ("pall35", "pall", 0.35, "ALL:0.35", "pall35o"),
    ("pall50", "pall", 0.50, "ALL:0.50", "pall50o"),
    ("pall75", "pall", 0.75, "ALL:0.75", "pall75o"),
]
NI, TI, KNOWN, UNITS = 6, 10, 0.36, (0, 1)
REFS = {0.30: ("d98_t030", 3), 0.33: ("d95_t", 3), 0.36: ("d96_t036", 3), 0.43: ("d96_t043", 3)}
NOMINAL, BROAD, ALLENS, F1, LL = ("d119_k099", 4, 1), ("d96_broad", 4, 1), ("d135_all", 4, 1), ("d95_k028", 4, 1), ("d122_t030", 4, 4)


def cond(name):
    for i, c in enumerate(CONDS):
        if c[0] == name:
            return i, c
    raise SystemExit("unknown condition %s" % name)


SB = int(os.environ.get("D140_SEED_BASE", "") or 140000)  # design 141: fresh-seed rerun (default 140000)
ARMS = os.environ.get("D140_ARMS", "nominal broad oracle").split()  # design 141: fixed arms evaluated (default all three)


def base(i, f):
    return SB + 2000 * (i + 1) + 150 * f


def tt(x):
    return "%02d" % round(x * 100)


def kp_arg(kp):
    return "ALL:1.0" if kp == "-" else kp


def cap_of(true, kp):
    return true if kp == "-" and true < 1.0 else 1.0


def names(i, letter, f):
    cell, ipre, true, kp, opre = FAULTS[f]
    b = base(i, f)
    first = ["%s%s_%s_%d" % (ipre, tt(true), letter, b + 10 + j) for j in range(1, NI + 1)]
    second = ["%s%s_%s_%d" % (ipre, tt(true), letter, b + 60 + j) for j in range(1, NI + 1)]
    offs = ["%s%s_%s_%d" % (opre, tt(KNOWN), letter, b + 110 + j) for j in range(1, NI + 1)]
    return first, second, offs


def log_job(name, alpha, kp, letter, walker):
    seed = int(name.split("_")[-1])
    return "scripts/d107_log_job.sh %s %s %d %s %d %s %s" % (name, alpha, seed, letter, TI, walker, kp_arg(kp))


def members(p, n, first):
    return ",".join("%s_p%d" % (p, first + k) for k in range(n))


def ev(kind, name, spec, letter, cap, kp, off):
    return ["scripts/d140_ev_job.sh %s %s %s %s %.2f %s %d %s" % (kind, name, spec, letter, cap, kp, u, off) for u in UNITS]


def oracle(cell, true, kp, d20):
    """(eval name suffix, kind, spec) of the oracle arm of a cell."""
    if cell == "none":
        return "%s_ens" % NOMINAL[0], "s", members(*NOMINAL)
    if cell.startswith("pcap"):
        p, n = REFS[true]
        return "%s_ens3" % p, "s", members(p, n, 1)
    if cell.startswith("leg"):
        leg = cell[3:5]
        return "teacher_%s" % leg, "t", "%s/d120_l_%s_p1_028_038/dr" % (d20, leg)
    return "%s_ens" % ALLENS[0], "s", members(*ALLENS)


def main():
    mode, name = sys.argv[1], sys.argv[2]
    i, (cname, nui, letter, cset, cal) = cond(name)
    if mode == "cond":
        print("%d %s %s %s %s" % (i, letter, cset, cal, nui or "-"))
    elif mode == "phase1":
        walker = sys.argv[3]
        for f, (cell, ipre, true, kp, opre) in enumerate(FAULTS):
            for n in names(i, letter, f)[0]:
                print(log_job(n, cap_of(true, kp), kp, letter, walker))
    elif mode == "idargs":  # d117_identify.py arguments per cell: CELL TRUE BASE_N BASE_0 NN N0 IPRE OPRE
        for f, (cell, ipre, true, kp, opre) in enumerate(FAULTS):
            b = base(i, f)
            print("%s %.2f %d %d %d %d %s %s" % (cell, true, b if letter == "n" else 0, b if letter == "0" else 0,
                                                 int(letter == "n"), int(letter == "0"), ipre, opre))
    elif mode == "calib":
        walker, b = sys.argv[3], 170000 + 100 * i
        for t, o, al, kp in (("vnom", 0, 1.0, "ALL:1.0"), ("vcap40", 10, 0.4, "ALL:1.0"), ("vall75", 20, 1.0, "ALL:0.75")):
            for j in range(1, 5):
                print("fcal scripts/d107_log_job.sh %s_n_%d %s %d n 70 %s %s" % (t, b + o + j, al, b + o + j, walker, kp))
        print("calib scripts/d100_log_job.sh nom_n_7901 1.0 7901 n 70 %s ALL:1.0" % walker)
        print("calib scripts/d100_log_job.sh cap40_n_7902 0.4 7902 n 70 %s ALL:1.0" % walker)
        print("calib scripts/d100_log_job.sh all75_n_7703 1.0 7703 n 70 %s ALL:0.75" % walker)
        s = b + 30
        for leg in ("FR", "FL", "RR", "RL"):
            for j in range(2):
                s += 1
                print("lcal scripts/d107_log_job.sh lcal%s_n_%d 1.0 %d n 70 %s %s:0" % (leg, s, s, walker, leg))
    elif mode == "phase2":  # second set and offset logs the sessions need (identification after phase 1 + leg decisions)
        walker, sess = sys.argv[3], json.load(open(sys.argv[4], encoding="utf-8"))
        drop = open("drop06.txt", "w")
        for f, (cell, ipre, true, kp, opre) in enumerate(FAULTS):
            s = json.load(open("identification_%s.json" % cell, encoding="utf-8"))
            assert len(s) == 1, cell
            key, v = next(iter(s.items()))
            leg = sess["identification_%s · %s" % (cell, key)]
            first, second, offs = names(i, letter, f)
            assert v["ident_logs"] == first, (v["ident_logs"], first)
            if leg is not None:
                continue
            cls = v["A"]["cls"]
            if cls == "cap":
                for n in second:
                    print(log_job(n, cap_of(true, kp), kp, letter, walker))
                    drop.write(n + "\n")
            if cls in ("cap", "ALL"):
                for n in offs:
                    print(log_job(n, KNOWN, kp, letter, walker))
    elif mode == "needed":  # ranges the routes use: sessions without a leg decision whose confirmed cap read c > 0.30 (d127_route.py)
        sess = json.load(open(sys.argv[3], encoding="utf-8"))
        rng = {l.split()[0]: l.split()[2] for l in open("ranges.txt")}
        need = set()
        for f, (cell, ipre, true, kp, opre) in enumerate(FAULTS):
            s = json.load(open("identification_%s.json" % cell, encoding="utf-8"))
            key, v = next(iter(s.items()))
            if sess["identification_%s · %s" % (cell, key)] is None and "lo" in v and v["A"]["c"] > 0.30 + 1e-9:
                need.add("%.2f" % v["lo"])
        for lo in sorted(need):
            print(lo, rng[lo])
    elif mode == "fixed":
        off, d20 = sys.argv[3], sys.argv[4]
        for f, (cell, ipre, true, kp, opre) in enumerate(FAULTS):
            cap = cap_of(true, kp)
            arms = [("%s_ens" % NOMINAL[0], "s", members(*NOMINAL)), ("%s_ens" % BROAD[0], "s", members(*BROAD)), oracle(cell, true, kp, d20)]
            arms = [a for a, k in zip(arms, ("nominal", "broad", "oracle")) if k in ARMS]  # design 141 option
            seen = set()
            for suf, kind, spec in arms:
                if suf in seen:
                    continue
                seen.add(suf)
                for x in ev(kind, "%s-%s" % (cell, suf), spec, letter, cap, kp, off):
                    print(x)
    elif mode == "method":  # the routed policy of every session (routed/ from d127_route.py, sessions.json from d134_integrate.py)
        off, d20, sess = sys.argv[3], sys.argv[4], json.load(open(sys.argv[5], encoding="utf-8"))
        rng = {l.split()[0]: l.split()[2] for l in open("ranges.txt")}
        out = {}
        for f, (cell, ipre, true, kp, opre) in enumerate(FAULTS):
            cap = cap_of(true, kp)
            s = json.load(open("routed/identification_%s.json" % cell, encoding="utf-8"))
            key, v = next(iter(s.items()))
            leg = sess["identification_%s · %s" % (cell, key)]
            jobs = []
            if leg is not None:
                route, pol = "leg:" + leg, "teacher_%s" % leg
                jobs = ev("t", "%s-%s" % (cell, pol), "%s/d120_l_%s_p1_028_038/dr" % (d20, leg), letter, cap, kp, off)
            elif v["route"] == "cap":
                p = rng["%.2f" % v["lo"]]
                route, pol = "cap", "%s_ens" % p
                jobs = ev("s", "%s-%s" % (cell, pol), members(p, 4, 1), letter, cap, kp, off)
            elif v["route"] == "guard":
                route, pol = "guard", "d128_g_ens"
                jobs = ev("s", "%s-%s_ens" % (cell, F1[0]), members(*F1), letter, cap, kp, off) + \
                    ev("s", "%s-%s_ens" % (cell, LL[0]), members(*LL), letter, cap, kp, off)
            elif v["route"] == "allens":
                route, pol = "allens", "%s_ens" % ALLENS[0]
                jobs = ev("s", "%s-%s" % (cell, pol), members(*ALLENS), letter, cap, kp, off)
            else:
                assert v["route"] == "none", v["route"]
                route, pol = "none", "%s_ens" % NOMINAL[0]
                jobs = ev("s", "%s-%s" % (cell, pol), members(*NOMINAL), letter, cap, kp, off)
            out[cell] = dict(route=route, policy=pol, cap="%.2f" % cap)
            for x in jobs:
                print(x)
        json.dump(out, open("method_routes.json", "w"), indent=1)
    else:
        raise SystemExit("unknown mode %s" % mode)


if __name__ == "__main__":
    main()
