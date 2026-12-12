"""Design 67: the student's own walking record for the recovery threshold kappa, under nuisance domain randomization
(D67_NDR: friction, trunk mass and command delay per robot, redrawn at every reset). KIND=cap runs d52_record.py (design 52
format: two envs, /work/s03, /work/s06); KIND=leg runs d65_record.py (design 65: start variation, six seeds, 12 records).
Usage: d67_record.py KIND ARGS-OF-THAT-SCRIPT..."""
import sys

import d67_ndr

if __name__ == "__main__":
    kind = sys.argv.pop(1)
    assert kind in ("cap", "leg"), kind
    batch, ndr = d67_ndr.preload()
    assert ndr, "D67_NDR must be set"
    if kind == "cap":
        import d52_record as target
    else:
        import d65_record as target
    target.main()
