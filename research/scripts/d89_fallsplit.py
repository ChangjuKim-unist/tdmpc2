"""Design 89 (unregistered): split falls of identification logs into walking falls and settling falls (0.5 s after a reset).
Usage: docker run -i -v <d89 logs>:/l:ro -v <d85 logs>:/m:ro simdist:latest python - < d89_fallsplit.py"""
import numpy as np,glob,os
for root,pat in (("/l","cap36_n_*"),("/l","cap36_0_*"),("/l","cap48_n_*"),("/l","cap48_0_*"),("/m","cap43_n_*"),("/m","cap43_0_*")):
    for d in sorted(glob.glob(f"{root}/{pat}")):
        A=S=T=0; sec=0
        for s in ("s03","s06"):
            with np.load(f"{d}/{s}/observations.npz") as o:
                f=o["fall_after"].astype(bool); st=o["settling"].astype(bool); T+=len(f)
                A+=int((f&~st).sum()); S+=int((f&st).sum()); sec+=float((~st).sum()*.02)
        print(os.path.basename(d),"walking",A,"settling",S,"walk_s",round(sec,1),"ticks",T,flush=True)
