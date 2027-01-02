# 설계 152 준비: 단일 순차 검정 dev 재생 (등록 안 함)

- 요약과 출력: `research/results/d152_replay/` (summary_ko.md).
- 데이터: 스크립트 폴더 옆 `c_X/` (X = 0, n, h1, h2, d1, d2)에 gpu1 파일을 복사해 둔다. 커밋하지 않는다.
  - td/d148/c_X: L.npz, scores.npz, sb.json, cells.json, identification_*.json 등
  - td/d149/a/c_X: gs.json, gs_trig.json, scores_w1.npz
  - td/d151/a/c_X: fs.json, fs_trig.json
- 순서: `build2.py` (25행 묶음, 모델 L · A와 A fine 누적) → `seq_replay.py L 25`, `seq_replay.py A 50` (한 모델 묶음) → `grid1.py` (한 모델 격자) → `emu*.py`, `final_dev.py` (후보 흉내), `sizek.py` (첫 k 로그 크기 읽기).
- 호스트 python3 + numpy. `research/scripts`의 d90_lib를 import한다.
