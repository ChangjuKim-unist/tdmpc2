"""Design 94 development (unregistered): where short-log size misses come from; logs of designs 77/78/80 (dev.npz) and 85-89 (held.npz)."""
import sys, numpy as np
sys.path.insert(0,"/run/scripts")
from d90_lib import *
Zs=[Scores("/run/dev.npz"),Scores("/run/held.npz")]
g=[]  # (Z, true, cond, names)
for zi,Z in enumerate(Zs):
    d={}
    for n in Z.logs:
        if n.startswith("cap"): d.setdefault((n.split("_")[0],n.split("_")[1],n.split("_")[2][:-1]),[]).append(n)
    for (t,c,b),v in d.items():
        if len(v)==3: g.append((zi,int(t[3:])/100,c,v))
print(len(g),sorted({(t,c) for _,t,c,_ in g}))
for c in "n0":
    T=[x for x in g if x[2]==c and x[1]<.47 and x[1]>=.30]; O=[x for x in g if x[2]==c and abs(x[1]-.48)<1e-6]
    print(c,"test groups",len(T),"offset groups",len(O))
    for ti in (5,8,10,15,None):
        r={rep:np.array([Zs[z].size(v,ti,rep)-t for z,t,_,v in T]) for rep in "AB"}
        f=np.mean([Zs[z].falls(v,ti)[0] for z,t,_,v in T])
        print(f"  raw Ti {ti}: "+" ".join(f"{k} {x.mean():+.3f} sd {x.std(ddof=1):.3f} [{x.min():+.2f},{x.max():+.2f}]" for k,x in r.items())+f" falls {f:.1f}")
    for to in (10,15,20,25,None):
        r={rep:np.array([Zs[z].size(v,to,rep)-.48 for z,t,_,v in O]) for rep in "AB"}
        f=np.mean([Zs[z].falls(v,to)[0] for z,t,_,v in O])
        print(f"  off To {to}: "+" ".join(f"{k} {x.mean():+.3f} sd {x.std(ddof=1):.3f} [{x.min():+.2f},{x.max():+.2f}]" for k,x in r.items())+f" falls {f:.1f}")
