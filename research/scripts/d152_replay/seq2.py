import pickle, sys, json
import numpy as np
sys.path.insert(0, "/home/rml/tdmpc2/research/scripts")
from d90_lib import cls
from pathlib import Path
ROOT = Path(__file__).parent
FAMS = ["none", "cap", "ALL", "FR", "FL", "RR", "RL"]
TRUTH = {"none": "none", "pcap30": "cap", "pcap33": "cap", "pcap36": "cap", "pcap43": "cap", "legFR0": "FR", "legFL0": "FL",
         "legRR0": "RR", "legRL0": "RL", "pall35": "ALL", "pall50": "ALL", "pall75": "ALL"}
out, names = pickle.load(open(ROOT / "blocks_LA25.pkl", "rb"))
fam = np.array([cls(h) for h in names]); NONE = names.index("none")
idx = {f: np.nonzero(fam == f)[0] for f in FAMS}
def seqs(mode, wL=1.0, wA=1.0):
    S = {}
    for key, rows in out.items():
        JL = np.array([r[5] for r in rows]); JA = np.array([r[6] for r in rows])
        if mode == "sumlog":
            E = wL * np.log(JL / JL[:, [NONE]]) + wA * np.log(JA / JA[:, [NONE]])
        elif mode == "L":
            E = np.log(JL / JL[:, [NONE]])
        elif mode == "A":
            E = np.log(JA / JA[:, [NONE]])
        FE = np.stack([E[:, idx[f]].min(1) for f in FAMS], 1)
        o = np.argsort(FE, 1); ar = np.arange(len(E))
        S[key] = dict(k=np.array([r[0] for r in rows]), w=np.array([r[3] for r in rows]), f=np.array([r[4] for r in rows]),
                      n=np.array([r[2] for r in rows]), FE=FE, lead=o[:, 0], mg=np.exp(FE[ar, o[:, 1]] - FE[ar, o[:, 0]]))
    return S
def decide(s, A, N, nmin=0):
    hit = np.nonzero((s["mg"] >= A) & (s["w"] >= N) & (s["n"] >= nmin))[0]
    if len(hit):
        i = hit[0]; return FAMS[s["lead"][i]], float(s["w"][i]), int(s["f"][i]), False
    i = len(s["w"]) - 1
    return FAMS[s["lead"][i]], float(s["w"][i]), int(s["f"][i]), True
LEGM = np.isin(fam, ["FR", "FL", "RR", "RL"])
def seqs_v1(legw=1.0):
    """legs scored by model L, other hypotheses by model A (log ratio vs each model's none)."""
    S = {}
    for key, rows in out.items():
        JL = np.array([r[5] for r in rows]); JA = np.array([r[6] for r in rows])
        EL = np.log(JL / JL[:, [NONE]]); EA = np.log(JA / JA[:, [NONE]])
        E = np.where(LEGM[None, :], legw * EL, EA)
        FE = np.stack([E[:, idx[f]].min(1) for f in FAMS], 1)
        o = np.argsort(FE, 1); ar = np.arange(len(E))
        S[key] = dict(k=np.array([r[0] for r in rows]), w=np.array([r[3] for r in rows]), f=np.array([r[4] for r in rows]),
                      n=np.array([r[2] for r in rows]), FE=FE, lead=o[:, 0], mg=np.exp(FE[ar, o[:, 1]] - FE[ar, o[:, 0]]))
    return S
F3 = ["none", "cap", "ALL"]
def seqs3(mode, wL=1.0, wA=1.0):
    """families none/cap/ALL only (legs handled first by the leg line)."""
    S = {}
    for key, rows in out.items():
        if key[1].startswith("leg"): continue
        JL = np.array([r[5] for r in rows]); JA = np.array([r[6] for r in rows])
        EL = np.log(JL / JL[:, [NONE]]); EA = np.log(JA / JA[:, [NONE]])
        E = wL * EL + wA * EA
        FE = np.stack([E[:, idx[f]].min(1) for f in F3], 1)
        o = np.argsort(FE, 1); ar = np.arange(len(E))
        S[key] = dict(k=np.array([r[0] for r in rows]), w=np.array([r[3] for r in rows]), f=np.array([r[4] for r in rows]),
                      n=np.array([r[2] for r in rows]), FE=FE, lead=o[:, 0], mg=np.exp(FE[ar, o[:, 1]] - FE[ar, o[:, 0]]),
                      allm=np.exp(np.minimum(FE[:, 0], FE[:, 1]) - FE[:, 2]))
    return S
def decide3(s, A, N):
    hit = np.nonzero((s["mg"] >= A) & (s["w"] >= N))[0]
    if len(hit):
        i = hit[0]; return F3[s["lead"][i]], float(s["w"][i]), int(s["f"][i]), False, i
    i = len(s["w"]) - 1
    return F3[s["lead"][i]], float(s["w"][i]), int(s["f"][i]), True, i
