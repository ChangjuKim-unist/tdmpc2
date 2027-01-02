from seq_an import *
TRUTH = {"none": "none", "pcap30": "cap", "pcap33": "cap", "pcap36": "cap", "pcap43": "cap", "legFR0": "FR", "legFL0": "FL",
         "legRR0": "RR", "legRL0": "RL", "pall35": "ALL", "pall50": "ALL", "pall75": "ALL"}
def decide(s, A, N, end_rule="guard"):
    hit = np.nonzero((s["mg"] >= A) & (s["w"] >= N))[0]
    if len(hit):
        i = hit[0]; return FAMS[s["lead"][i]], s["w"][i], s["f"][i]
    i = len(s["w"]) - 1
    return ("undec:" + FAMS[s["lead"][i]]), s["w"][i], s["f"][i]
if __name__ == "__main__":
    for tag in ["L25", "A25", "A50"]:
        seq = load(tag)
        print("=====", tag, " per A,N: right family / 72, wrong list (cell cond->fam), undecided count, mean walk s to decision by truth family")
        for A in [1.02, 1.03, 1.05, 1.08, 1.10]:
            for N in [0, 5, 10, 20, 40]:
                right = 0; wrong = []; und = 0; ws = {}
                for (c, cell), s in seq.items():
                    fam, w, f = decide(s, A, N)
                    t = TRUTH[cell]
                    if fam == t: right += 1
                    elif fam.startswith("undec"): und += 1; wrong.append(f"{cell}/{c}:{fam}") if cell != "none" else None
                    else: wrong.append(f"{cell}/{c}:{fam}")
                    tf = "leg" if cell.startswith("leg") else t
                    ws.setdefault(tf, []).append(w)
                print(f" A={A} N={N:2d} right={right:2d} und={und:2d} walk " + " ".join(f"{k}={np.mean(v):.0f}" for k, v in ws.items()) + " | " + " ".join(wrong[:14]) + (" ..." if len(wrong) > 14 else ""))
