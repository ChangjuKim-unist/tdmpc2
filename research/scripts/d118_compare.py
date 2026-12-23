"""Design 118: L4 of the continued teachers and the paired comparison with the design-107 teachers on the same switch points.
Reads the d112_switch_report.py outputs of both arms (OLD = design-107 teacher p1, NEW = design-118 continued teacher): the per-cell
table "|legXX0 · c|logs|mean [max]|zero share|", the CHECK line and the L4 line. Prints one table (per leg and condition: logs, mean
falls after the switch old -> new, zero-fall share old -> new), the totals, and the lines
  "L4n 만족|불만족"   (NEW: mean <= 0.25 in every cell, d112_switch_report's own verdict)
  "개선 예|아니오"     (NEW total falls after the switch < OLD total)
  "CHECK ok|FAIL"      (both arms' switch logs equal their student logs before the switch).
Host python3. Usage: d118_compare.py L4_OLD.txt L4_NEW.txt"""
import re
import os
import sys


OLD, NEW = os.environ.get("D118_OLD", "107"), os.environ.get("D118_NEW", "118")  # design labels of the two arms (design 120 sets them)

def parse(path):
    cells, check, l4 = {}, None, None
    for line in open(path):
        m = re.match(r"\|(leg\w+ · [n0])\|(\d+)\|([\d.]+) \[(\d+)\]\|(\d+)%\|", line.strip())
        if m:
            cells[m.group(1)] = (int(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5)))
        if line.startswith("CHECK"):
            check = line.startswith("CHECK ok")
        if line.startswith("L4 "):
            l4 = line.strip() == "L4 만족"
    assert cells and check is not None and l4 is not None, path
    return cells, check, l4


def main():
    old, ok_o, _ = parse(sys.argv[1])
    new, ok_n, l4n = parse(sys.argv[2])
    assert set(old) == set(new), (sorted(old), sorted(new))
    print(f"|다리 · 조건|바꾼 로그|바꾼 뒤 걷기 낙상 평균: 설계 {OLD} 선생 → 설계 {NEW} 선생|바꾼 뒤 낙상 없음: {OLD} → {NEW}|")
    print("|---|---:|---:|---:|")
    to = tn = 0.0
    for k in sorted(old):
        no, mo, _, zo = old[k]
        nn, mn, _, zn = new[k]
        assert no == nn, k
        to += mo * no
        tn += mn * nn
        print(f"|{k}|{no}|{mo:.2f} → {mn:.2f}|{zo}% → {zn}%|")
    print(f"\n바꾼 뒤 걷기 낙상 합: 설계 {OLD} 선생 {to:.0f}, 설계 {NEW} 선생 {tn:.0f}")
    print(f"L4n {'만족' if l4n else '불만족'}")
    print(f"개선 {'예' if tn < to else '아니오'}")
    print(f"CHECK {'ok' if ok_o and ok_n else 'FAIL'}")


if __name__ == "__main__":
    main()
