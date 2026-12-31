"""Design 144 (registered): job lists of the local two-walker identification run (host python3, no numpy).
Conditions dev 0 and n (d140_lib CONDS, indices 0 and 1), one design-140 session per fault cell, seed base D140_SEED_BASE = 250000.
Calibration walks (the design-140 "new condition" set, walked locally because the gpu1 copies are out of reach), for both the clean
condition (letter 0, no nuisance) and condition n (letter n, nuisance friction 0.5, add_mass 1.5, delay 1), all at SPEEDS 0.9 1.2:
  R (d95_k028): fcal v{nom,cap40,all75}_{C}_{B + o + j} (j = 1..4; 70 s; design-37 start variation), calib nom_{C}_{b75 + 1},
     cap40_{C}_{b75 + 2}, all75_{C}_{b74 + 3} (the fixed names d112_extract reads; 70 s), lcal{LEG}_{C}_{B + 30 + k} (two per leg;
     70 s; re-stand); B = 144000 (0) / 144100 (n); b75 = 8100 / 7900, b74 = 7800 / 7700.
  W (d143_ka): fcal only (the F_V model the W path reads), root fcal_w, B = 144200 (0) / 144300 (n).
Design 145: an optional BASE replaces the seed base B (same offsets; test-condition calibration walks of letter n).
Usage: d144_lib.py calib R|W C [BASE]   (prints "ROOT RESTAND JOB..." lines; ROOT = log root, RESTAND = 1 or -)"""
import sys

R = "d95_k028_p1,d95_k028_p2,d95_k028_p3,d95_k028_p4"
W = "d143_ka_p1,d143_ka_p2,d143_ka_p3,d143_ka_p4"
BASE = {("R", "0"): 144000, ("R", "n"): 144100, ("W", "0"): 144200, ("W", "n"): 144300}
B75, B74 = {"0": 8100, "n": 7900}, {"0": 7800, "n": 7700}


def calib(who, c, base=None):
    walker, b, out = (R if who == "R" else W), (base if base is not None else BASE[(who, c)]), []
    root = "fcal" if who == "R" else "fcal_w"
    for t, o, al, kp in (("vnom", 0, "1.0", "ALL:1.0"), ("vcap40", 10, "0.4", "ALL:1.0"), ("vall75", 20, "1.0", "ALL:0.75")):
        for j in range(1, 5):
            s = b + o + j
            out.append("%s - scripts/d107_log_job.sh %s_%s_%d %s %d %s 70 %s %s" % (root, t, c, s, al, s, c, walker, kp))
    if who == "R":
        out.append("calib - scripts/d100_log_job.sh nom_%s_%d 1.0 %d %s 70 %s ALL:1.0" % (c, B75[c] + 1, B75[c] + 1, c, walker))
        out.append("calib - scripts/d100_log_job.sh cap40_%s_%d 0.4 %d %s 70 %s ALL:1.0" % (c, B75[c] + 2, B75[c] + 2, c, walker))
        out.append("calib - scripts/d100_log_job.sh all75_%s_%d 1.0 %d %s 70 %s ALL:0.75" % (c, B74[c] + 3, B74[c] + 3, c, walker))
        s = b + 30
        for leg in ("FR", "FL", "RR", "RL"):
            for _ in range(2):
                s += 1
                out.append("lcal 1 scripts/d107_log_job.sh lcal%s_%s_%d 1.0 %d %s 70 %s %s:0" % (leg, c, s, s, c, walker, leg))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "calib":
        print("\n".join(calib(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)))
    else:
        raise SystemExit("unknown mode")
