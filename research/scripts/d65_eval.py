"""Design 65: IRG-v7c with the recovery threshold kappa taken from the design-65 own records (twelve: six seeds x two
speeds, with the evaluation's start variation; d65_record.py) instead of the single-seed record without variation.
Everything else is unchanged. D65_FAULT=uniform runs in the design-64 root (logs 42-47, d64_eval) and D65_FAULT=leg in the
design-62 root (logs 36-41, d62_eval). Arms: d65_irg (true fault) and d65_irg_repaired (fault-free diagnostic)."""
import os
import sys
from pathlib import Path

import d54_switch

FAULT = os.environ["D65_FAULT"]
assert FAULT in ("uniform", "leg")
RECORDS = 12
_calibrate = d54_switch.LegRepairSwitch.calibrate_repair


def calibrate_repair(self, directories):
    assert [str(d) for d in directories] == ["/own/s03", "/own/s06"], directories
    records = sorted(Path("/own").glob("s0[36]_*"))
    assert len(records) == RECORDS and not Path("/own/s03").exists(), records
    out = _calibrate(self, records)
    out["records"] = [r.name for r in records]
    print(f"D65 kappa from {len(records)} records: {out['kappa']:.4f} ({out['sums']} sums)", flush=True)
    return out


d54_switch.LegRepairSwitch.calibrate_repair = calibrate_repair


def main():
    arm, log = sys.argv[1], sys.argv[2]
    suffix = {"d65_irg": "", "d65_irg_repaired": "_repaired"}[arm]
    if FAULT == "uniform":
        import d64_eval
        sys.argv = [sys.argv[0], "irg7" + suffix, log]
        d64_eval.main()
    else:
        import d62_eval
        sys.argv = [sys.argv[0], "irg7c" + suffix, log]
        d62_eval.base.main()


if __name__ == "__main__":
    main()
