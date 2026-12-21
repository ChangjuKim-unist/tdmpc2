"""Design 102 identification: d100_identify.py with the design-72 class thresholds chosen in stage A.
D102_CLASS="ACCEPT MARGIN MIN_NONE" (environment) replaces d90_lib.ACCEPT, MARGIN and MIN_NONE before d100_identify.py runs;
everything else (size reading, offset, range, output keys) is d100_identify.py unchanged. Arguments as d100_identify.py.
Usage (simdist image): D102_CLASS="0.998 1.05 1000" d102_identify.py SCORES.npz OUT.json TRUE ... READ"""
import os
import runpy
import sys
from pathlib import Path

here = Path(__file__).parent
sys.path.insert(0, str(here))
import d90_lib  # noqa: E402

a, m, n = os.environ["D102_CLASS"].split()
d90_lib.ACCEPT, d90_lib.MARGIN, d90_lib.MIN_NONE = float(a), float(m), int(n)
print(f"class thresholds ACCEPT {d90_lib.ACCEPT} MARGIN {d90_lib.MARGIN} MIN_NONE {d90_lib.MIN_NONE} MIN_FAULT {d90_lib.MIN_FAULT}")
runpy.run_path(str(here / "d100_identify.py"), run_name="__main__")
