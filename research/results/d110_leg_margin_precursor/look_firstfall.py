"""Unregistered look: walking seconds before the first walking fall, student leg logs (design 110 stage B and design 108/109)."""
import sys
import numpy as np
for path in sys.argv[1:]:
    z = np.load(path)
    names = sorted({k.rsplit("/", 2)[0] for k in z.files if k.endswith("/walk")})
    cells = {}
    for n in names:
        kind = n.split("_")[0] + "·" + n.split("_")[1]
        if not kind.startswith("leg"):
            continue
        firsts = []
        for s in ("s03", "s06"):
            w, f = z[f"{n}/{s}/walk"], z[f"{n}/{s}/fall"]
            i = np.argmax(f > 0) if f[-1] > 0 else None
            firsts.append(w[i] / 50 if i is not None else np.inf)
        cells.setdefault(kind, []).append(firsts)
    for k, v in sorted(cells.items()):
        a = np.array(v)
        s03 = a[:, 0]
        print(path.split("/")[-3], k, "logs", len(a), "s03 first fall s: <1s %d, <2s %d, <3s %d, none %d" % ((s03 < 1).sum(), (s03 < 2).sum(), (s03 < 3).sum(), np.isinf(s03).sum()),
              "median", np.round(np.median(s03), 2), "| s06 <1s %d none %d" % ((a[:, 1] < 1).sum(), np.isinf(a[:, 1]).sum()))
