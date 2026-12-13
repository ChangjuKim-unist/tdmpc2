"""Design 71 report: joint-residual identification on 24 fresh short logs, judged by the registered criteria
I1 (every fault-free log -> none), I2 (every fault log -> its class: cap / FL leg / RR leg), I3 (size: cap 0.30 or 0.35, leg
K_p <= 0.25), main analysis = first 250 scored ticks per speed; secondary = every scored tick; falls before the 250th scored
tick per speed (quality: what a short collection costs) and over the whole 30 s collection.
Usage: d71_report.py RUN_COPY OUT_DIR  (RUN_COPY holds identification.json and logs/NAME/s0x/observations.npz)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d71_identify as I  # noqa: E402

KIND = {"nominal": "고장 없음", "cap30": "토크 상한 30%", "legFL0": "FL K_p = 0", "legRR0": "RR K_p = 0"}


def judge(kind, dec):
    if dec is None:
        return False, False, False
    if kind == "nominal":
        return dec == "none", True, True
    cls = {"cap30": dec.startswith("cap"), "legFL0": dec.startswith("FL"), "legRR0": dec.startswith("RR")}[kind]
    if kind == "cap30":
        size = cls and float(dec[3:]) <= 0.351
    else:
        size = cls and float(dec[2:]) <= 0.251
    return True, cls, size


def falls(folder, limit):
    out = []
    for s in ("s03", "s06"):
        f = folder / s / "observations.npz"
        if not f.exists():
            continue
        p, a, idx = I.load(folder / s)
        with np.load(f) as d:
            ep = d["episode"]
        stop = idx[limit - 1] if (limit and len(idx) >= limit) else len(ep) - 1
        out.append(int(len(np.unique(ep[:stop + 1])) - 1))
    return sum(out)


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    ident = json.loads((run / "identification.json").read_text())
    rows, res = [], {}
    for name, r in sorted(ident.items()):
        kind, cond = name.split("_")[0], name.split("_")[1]
        j_main, j_full = judge(kind, r["main"]["decision"]), judge(kind, r["full"]["decision"])
        fm, ff = falls(run / "logs" / name, I.MAIN_TICKS), falls(run / "logs" / name, None)
        res[name] = dict(kind=kind, cond=cond, main=r["main"], full=r["full"], ok_main=j_main, ok_full=j_full,
                         falls_main=fm, falls_full=ff)
        rows.append(name)
    def crit(key):
        I1 = all(v[key][0] for v in res.values() if v["kind"] == "nominal")
        I2 = all(v[key][1] for v in res.values() if v["kind"] != "nominal")
        I3 = all(v[key][2] for v in res.values() if v["kind"] != "nominal")
        return I1, I2, I3
    I1, I2, I3 = crit("ok_main")
    S1, S2, S3 = crit("ok_full")
    complete = len(res) == 24
    passed = bool(I1 and I2 and I3 and complete)
    if passed:
        rule = "1 · 통과 → 관절 잔차 식별과 회복 감지를 IRG 방법으로 넣는 논문 수정과 실기 수집 절차를 사용자에게 제안"
    elif not complete:
        rule = "4 · 로그가 24개 미만(수집 실패) → 사용자 보고"
    elif not I1:
        rule = "2 · I1 미통과 → 교란 무작위화 고장 없음 기록을 보정에 넣은 관절 모델로 다시 식별(설계 하나)"
    elif all(v["ok_main"][1] and v["ok_main"][2] for v in res.values() if v["kind"] in ("cap30", "legFL0")):
        rule = "3 · RR에서만 미통과 → 다리별 보정 로그를 넣은 관절 모델(설계 하나)"
    else:
        rule = "4 · 규칙 2·3 밖의 미통과 → 사용자 보고"
    L = ["# Go1 관절 잔차 식별, 짧은 수집 (설계 71)", "",
         f"**종합 판정** · {'통과' if passed else '미통과'} (I1 고장 없음 기각 {'통과' if I1 else '미통과'}, I2 종류 {'통과' if I2 else '미통과'}, "
         f"I3 크기 {'통과' if I3 else '미통과'}, 로그 {len(res)}/24). 다음 단계 규칙: {rule}.", "",
         "주 분석 = 속도마다 처음 250 채점 스텝(약 5초씩). 보조 = 30초 수집 전체.", "",
         "|로그|조건|참|주 분석 판정|최선 / 손실비|보조 판정|넘어짐 (주 분석 구간)|넘어짐 (30초 전체)|", "|---|---|---|---|---|---|---:|---:|"]
    for name in rows:
        v = res[name]
        m, f = v["main"], v["full"]
        mark = lambda ok: "맞음" if all(ok) else "틀림"  # noqa: E731
        L.append(f"|{name}|{'교란' if v['cond'] == 'n' else '없음'}|{KIND[v['kind']]}|{m['decision']} ({mark(v['ok_main'])})|"
                 f"{m.get('best')} / {m.get('ratio', float('nan')):.3f}|{f['decision']} ({mark(v['ok_full'])})|{v['falls_main']}|{v['falls_full']}|")
    L += ["", f"보조 판정(30초 전체) · I1 {S1}, I2 {S2}, I3 {S3}.", ""]
    for kind in KIND:
        for cond in ("n", "0"):
            vs = [v for v in res.values() if v["kind"] == kind and v["cond"] == cond]
            if vs:
                L.append(f"- {KIND[kind]} · {'교란' if cond == 'n' else '교란 없음'}: 넘어짐 주 분석 구간 {[v['falls_main'] for v in vs]}, "
                         f"30초 전체 {[v['falls_full'] for v in vs]}")
    summary = dict(passed=passed, I1=I1, I2=I2, I3=I3, secondary=dict(I1=S1, I2=S2, I3=S3), complete=complete, rule=rule, logs=res)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
