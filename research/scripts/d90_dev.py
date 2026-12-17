"""Design 90 development (unregistered): calibration length x log length on the design 77, 78 and 80 logs (d90_extract.py outputs).
Cap size: every identification group x every offset group of the same condition, replicates A and B; dD = share of pairs whose
true cap lies in U(c - D/100, c - D/100 + 0.10) (d4w12: width 0.12). Usage (simdist image): d90_dev.py NAME ... (/run/NAME.npz)"""
import sys, numpy as np
sys.path.insert(0,"/run/scripts")
from d90_lib import *
T3=lambda tag,c,b:[f"{tag}_{c}_{b+j}" for j in(1,2,3)]
ID={"n":[(.37,T3("cap37","n",8800+10*k)) for k in(1,2,3)]+[(.33,T3("cap33","n",8210)),(.37,T3("cap37","n",8410)),(.43,T3("cap43","n",8420))],
    "0":[(.37,T3("cap37","0",8900+10*k)) for k in(1,2,3)]+[(.33,T3("cap33","0",8310)),(.37,T3("cap37","0",8510)),(.43,T3("cap43","0",8520))]}
OF={"n":[T3("cap48","n",8840+10*k) for k in(1,2,3)]+[T3("cap48","n",8220)],"0":[T3("cap48","0",8940+10*k) for k in(1,2,3)]+[T3("cap48","0",8320)]}
truth=lambda n:{"nom":"none","cap":"cap","all":"ALL"}.get(n[:3]) or n[3:5]
cov=lambda e,d,w:np.mean((e>=d-w-1e-6)&(e<=d+1e-6))
for f in sys.argv[1:]:
    Z=Scores(f"/run/{f}.npz")
    g={}
    for n in Z.logs: g.setdefault((n.split("_")[0],n.split("_")[1],n.split("_")[2][:-1]),[]).append(n)
    g={k:v for k,v in g.items() if len(v)==3}
    for Ti,To in((None,None),(5,10),(5,15),(8,10),(8,15),(10,10),(10,15)):
        s=f"{f:8s} Ti {str(Ti):4s} To {str(To):4s}"
        for c in "n0":
            e=[]; 
            for r in "AB":
                a=[(t,Z.size(x,Ti,r)) for t,x in ID[c]]; o=[Z.size(x,To,r)-.48 for x in OF[c]]
                e+= [u-v-t for t,u in a for v in o]
            e=np.round(np.array(e),2)
            s+=f" | {c} {e.mean():+.3f} sd {e.std():.3f} [{e.min():+.2f},{e.max():+.2f}] d0 {cov(e,0,.1):.2f} d2 {cov(e,.02,.1):.2f} d3 {cov(e,.03,.1):.2f} d4w12 {cov(e,.04,.12):.2f}"
        bad=[(v[0][:-1],r,Z.decide(v,Ti,r)) for v in g.values() for r in "AB" if Z.decide(v,Ti,r)[0]!=truth(v[0])]
        bad1=sum(Z.decide([n],Ti,r)[0]!=truth(n) for n in Z.logs for r in "AB")
        s+=f" | class wrong: sessions {len(bad)}/{2*len(g)} single {bad1}/{2*len(Z.logs)}"
        print(s,flush=True)
        if bad: print("      ",bad[:6])
