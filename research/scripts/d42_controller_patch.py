"""Prepare an isolated SimDist controller copy with the submitted centered consensus."""
from pathlib import Path
import argparse

OLD = """                    worst = ret
                    for m in self.robust_models:"""
NEW = """                    centered = self.robust_cfg.get("mode") == "centered_min"
                    worst = ret - ret.mean(axis=1, keepdims=True) if centered else ret
                    for m in self.robust_models:"""
OLD2 = """                        worst = rm if select else jnp.minimum(worst, rm)"""
NEW2 = """                        if centered:
                            rm = rm - rm.mean(axis=1, keepdims=True)
                        worst = rm if select else jnp.minimum(worst, rm)"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    code = args.src.read_text()
    for old,new in [(OLD, NEW), (OLD2, NEW2)]:
        if code.count(old) != 1:
            raise ValueError("SimDist controller version differs from audited implementation")
        code = code.replace(old, new)
    args.dest.write_text(code)


if __name__ == "__main__":
    main()
