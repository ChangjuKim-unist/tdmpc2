import pickle, sys, json
import numpy as np
sys.path.insert(0, "/home/rml/tdmpc2/research/scripts")
from d90_lib import cls
from pathlib import Path
ROOT = Path(__file__).parent
FAMS = ["none", "cap", "ALL", "FR", "FL", "RR", "RL"]
def load(tag):
    out, names = pickle.load(open(ROOT / f"blocks_{tag}.pkl", "rb"))
    fam = np.array([cls(h) for h in names])
    idx = {f: np.nonzero(fam == f)[0] for f in FAMS}
    seq = {}
    for key, rows in out.items():
        J = np.array([r[5] for r in rows])
        FJ = np.stack([J[:, idx[f]].min(1) for f in FAMS], 1)  # family minima
        o = np.argsort(FJ, 1)
        lead = o[:, 0]; mg = FJ[np.arange(len(J)), o[:, 1]] / FJ[np.arange(len(J)), o[:, 0]]
        seq[key] = dict(k=np.array([r[0] for r in rows]), sp=[r[1] for r in rows], n=np.array([r[2] for r in rows]),
                        w=np.array([r[3] for r in rows]), f=np.array([r[4] for r in rows]), FJ=FJ, lead=lead, mg=mg)
    return seq
def v3(c):
    g = json.load(open(ROOT / f"c_{c}/gs.json"))["cells"]
    fs = json.load(open(ROOT / f"c_{c}/fs.json"))["cells"]
    cl = json.load(open(ROOT / f"c_{c}/cells.json"))["cells"]
    return {k: dict(G=v["arms"]["G"], FS=fs[k]["arms"]["G"], first=cl[k]["cls_first"], leg=cl[k]["leg"]) for k, v in g.items()}
