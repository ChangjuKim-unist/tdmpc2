# 설계 102 뒤 선행연구 확인: 다리 마비에서 식별 걷기 중 넘어짐 (2026-12-22, 등록 안 함)

질문: 설계 102의 식별 walker(cap U(0.28, 0.38) DR, 4-seed student ensemble)는 torque cap 고장에서 식별 걷기 중 넘어짐이 0이다. 그런데 실제 고장이 뒷다리 마비(RR K_p 0)이면 20 s 로그마다 55–66번 넘어지고, 판정이 나기 전까지(중앙값 7 s) 평균 148번 넘어진다. nuisance가 없으면 다리 고장을 "모든 관절 K_p 저하"로 잘못 읽는다(residual model 보정 걷기에 다리 고장이 없음). 예전 world-model planner(MPC)는 같은 고장에서 판정 전 0–1번 넘어졌다. cap과 다리 고장의 혼동은 0%다.
1. 정상 policy가 분포 밖일 때 고장을 식별하는 동안 로봇을 어떻게 지키는가(switching, safety filter, fallback)?
2. 한 다리 마비·잠김·약화에서 걷는 policy는 어떻게 학습하는가? 고장 다리를 proprioception으로 얼마나 빨리, 얼마나 믿을 만하게 찾는가?
3. 다리별 고장과 몸 전체 actuator 저하를 가르는 고장 isolation에는 어떤 보정·학습 자료가 필요한가?

검색: arXiv 도구(검색어는 기술 용어만)와 웹. 앞선 확인(`d101_fast_ident/literature.md`, `d99_safe_ident/literature.md`)의 Heirung & Mesbah 2019, 2611.36116, ASMP 2311.01405, Ni et al. 2606.19590, 2611.07320, Murguia & Ruths 1710.04407은 되풀이하지 않는다. arXiv 번호는 모두 get_abstract로 제목·초록을 확인했다. 괄호 안은 읽은 깊이다.

## (a) 논문 목록

1. **ReLimb, arXiv 2612.08960 (2026-12)** (문제 설정, 방법, 6장 온라인 반응, 8장 하드웨어, 결론 본문 읽음)
   - 바퀴-다리 로봇에서 마지막 0.1 s proprioception만 보는 policy 하나로 바퀴·종아리·다리 하나를 잃어도 계속 움직인다. "limp" 모터(토크 0, encoder는 정상 보고)도 학습 고장에 있다.
   - 관련: **limp 관절은 고장 신호가 전혀 없어도 모든 episode를 통과했다.** 우리 K_p 0과 같은 꼴이다. 고장 DR로 학습한 walker는 식별 없이 마비를 견딘다는 가장 강한 근거다. 다만 바퀴가 있고 속도가 0.3 m/s다.

2. **Hou et al., "Multi-Task Learning of Active Fault-Tolerant Controller for Leg Failures in Quadruped Robots", arXiv 2402.08996 (2024)** (방법, 결과 본문 읽음)
   - GRU로 짧은 관절 상태 이력을 encode하고, fault discriminator(MLP)가 건강/잠김/힘 잃음 세 상태 확률을 낸다. 이 확률로 저수준 policy 셋 가운데 하나를 고른다(50 Hz). SOLO8 실기에 zero-shot으로 옮겼다.
   - 관련: **"분류기 → 다른 walker로 전환"의 가장 가까운 예**다. 세 상태를 섞어 학습한 단일 policy("Mix")는 힘 잃음 고장을 거의 배우지 못했고 건강 걸음도 나빠졌다고 적는다.

3. **Cai, Mao, Sha, Cao, Caccamo, "Runtime Learning of Quadruped Robots in Wild Environments", arXiv 2503.04794 (2025)** (3.3절 coordinator·HA-Teacher, 4.3절 결과 본문 읽음)
   - Simplex 구조다. DRL policy가 걷다가 추종 오차가 "자기 학습 영역" 밖, 안전 집합 안으로 나가면 물리 모델(선형화한 중심 동역학 + LMI 되먹임) 제어기가 τ = 10 step 동안 넘겨받는다.
   - 관련: **Q1의 fallback switching 표준형**이다. 그러나 backup 제어기는 정상 actuator 모델을 가정한다. 다리 마비처럼 모델 자체가 바뀌는 고장은 다루지 않는다.

4. **DreamFLEX, arXiv 2502.05817 (2025)** (2.2절 고장 모델, 2.3절 FEMNet, 3.2절 시뮬레이션, 3.3절 실기 본문 읽음)
   - Unitree Go1이다. 관절 하나를 고르게 뽑아 잠김(목표각을 ±0.05 rad로 자름) 또는 약화(토크 × k_τ, k_τ ~ U(k_L, 0.25), curriculum으로 k_L → 0)를 건다. 6 frame 이력에서 12차원 관절 고장 벡터를 BCE로 추정하고 FiLM으로 latent를 조정한다. k_τ = 0, 1.0 m/s에서 속도 추종 오차 평균은 0.18 m/s다(FT-Net 0.28, Kim et al. 0.37).
   - 관련: **같은 Go1, 토크 0 관절 포함**이라 비교군으로 가장 가깝다. 다만 고장은 관절 하나이고 다리 전체가 아니다. 실기에서 FR 모터가 과열로 꺼졌을 때 "quickly detected"했다고 적지만 시간은 그림에만 있다.

5. **Turrisi, Pali, Oneto, Semini, "Mixture-of-Experts RL for Fault-Tolerant Legged Locomotion", arXiv 2606.25965 (2026)** (2장 방법, 3장 결과 본문 읽음)
   - Go2(IsaacLab)다. RMA처럼 이력에서 고장 class(무고장, LF, LH, LH+RH)를 cross-entropy로 지도학습하고, 그 class로 expert 하나를 one-hot으로 고른다. 모든 고장 class에서 같은 크기의 단일 policy보다 보상이 높다.
   - 관련: Q2·Q3. 다리 단위 class를 시뮬레이션 label로 학습한다. 검출 시간이나 넘어짐 횟수는 보고하지 않는다.

6. **ADAPT, arXiv 2312.17606 (2023)** (4장 방법, 부록 11장 다관절 저하 본문 읽음)
   - Unitree A1이다. 관절마다 저하율 d ∈ [0,1](τ_applied = τ(1−d))을 두고 teacher 12개를 학습해 transformer student로 distill한다. 모든 관절 동시 저하는 학습하지 않은 시험이다. 25% 이하 저하에서는 성능이 2.5% 미만으로 떨어진다.
   - 관련: Q3. **몸 전체 저하는 class가 아니라 일반화 시험으로만 다룬다.** 배치 때 d를 어디서 얻는지는 본문에서 확인하지 못했다.

7. **Stewart-Height, Jahagirdar, Matni, "Learning-Based Fault Detection for Legged Robots in Remote Dynamic Environments", arXiv 2604.03397 (2026)** (2장 자료, 4장 결과 본문 읽음)
   - Minitaur pronking이다. 정상 자료만으로 autoencoder를 학습하고, 재구성 오차 임계값 μ + xσ로 다리 손실을 이상으로 표시한다. 정상 표본 82.5–84.4%가 정상으로 판정되고(오경보 약 16–18%), 손상 표본은 96.9–99.9%가 이상으로 판정된다. offline이고 자료는 170 trial이다.
   - 관련: Q3. **정상 자료만으로는 "이상"까지만 알고 어느 다리인지는 모른다.** 오경보도 크다.

8. **ABS, arXiv 2401.17583 (2024)** (초록만)
   - agile policy와 recovery policy를 둔다. 학습한 reach-avoid value network가 둘 사이 전환을 정하고, recovery policy의 목적 함수로도 쓰인다.
   - 관련: Q1. 모델 기반 backup 대신 학습한 위험 값으로 전환하는 형태다. 장애물 충돌용이고 고장용이 아니다.

9. **Huang et al., "Conformal Policy Learning for Sensorimotor Control Under Distribution Shifts", arXiv 2311.01457 (2023)** (초록만)
   - conformal quantile로 관측 분포의 변화를 통계적 보장과 함께 검출하고, 성격이 다른 base policy(안전 대 속도) 사이를 전환한다. 실험 하나는 사족 로봇 active perception이다.
   - 관련: Q1. "분포 밖이면 보수적 policy로" 전환하는 트리거를 false alarm 보장과 함께 만드는 방법이다.

초록만 확인한 관련 논문: AcL 2503.21401(Go2, 고장 teacher 여러 개의 style reward로 student 하나, 다리 한두 개에 최대 4관절 고장), Saving the Limping 2210.00474(teacher-student, 관절 잠김, 실기), Gravina et al. 2608.07328(68 kg 사족 로봇, 동력 손실, gait 주파수를 행동에 추가), FT-WBC 2606.24466(Fault Estimator가 하체 이력에서 고장 관절을 예측).

## (b) 상위 3편: 걷는 중 고장이 생겼을 때 실제로 무엇을 하는가

| | ReLimb 2612.08960 | Hou et al. 2402.08996 | Runtime Learning 2503.04794 |
|---|---|---|---|
| 트리거 | 없음. 같은 policy가 계속 돈다. 모터 버스 flag는 0.2 s 늦게 꺼지고, limp 모터는 flag가 켜진 채로 남는다 | discriminator의 세 상태 확률(50 Hz) | 추종 오차가 자기 학습 영역(안전 집합 × η 0.7) 밖으로 나감. 안전 집합은 \|e_vx\| ≤ 0.4 m/s, \|e_h\| ≤ 0.15 m |
| 넘겨받는 것 | 넘겨받지 않음. policy 안의 두 linear head가 다리별 절단 정도와 모터별 토크 손실을 추정한다(학습 때만 시뮬레이션 정답으로 지도) | 고장 상태에 맞는 저수준 policy(잠김용, 힘 잃음용) | 물리 모델 HA-Teacher. 트리거 시점 상태로 다시 선형화하고 LMI로 되먹임 이득을 구해 10 step 동안 제어 |
| 학습 자료 | 무손상, reset 때 또는 이동 중 손상, 다리 여러 개 절단, 센서 끊김. 한쪽(왼쪽) 다리 손상만 학습하고 거울 대칭 평균으로 오른쪽을 덮는다. DR은 링크 질량 ×0.90–1.11, 토크 상한 ×0.85–1.05 | 1단계는 건강:잠김:힘 잃음 = 2:1:1 병렬 학습. 2단계는 episode 안에서 고장 시각을 무작위로 바꾸고 회복도 포함 | 고장 학습 없음(야외 지형 변화) |
| 잰 결과 | 56개 손상 class(448 조건), 5 seed에서 95.8 ± 1.4%가 이동 기준 통과. limp 관절은 flag 없이도 전부 통과. 이력을 0.2–2 s로 늘려도 좋아지지 않음(69.9 → 61.7% 대 0.1 s 기준). 실기 22회 넘어짐 0. 주행 중 케이블을 뽑아도 0.5–3 s 뒤 속도가 명령의 0.88–1.14배 | 1600 환경, 8 s, 0.4 m/s, 무작위 시각 고장에서 생존율이 단일 policy보다 높음. **수치는 그림에만 있어 확인하지 못했다.** 검출 시간도 보고하지 않음 | 표에는 넘어짐 여부만 있다(이 방법과 HA-Teacher 단독은 넘어지지 않음, CLF-DRL은 넘어짐). 학습 중 넘어짐 횟수는 그림에만 있다(확인 못 함). 시뮬레이션(Go2, Isaac Gym)만 |
| 우리와의 차이 | 바퀴-다리 로봇, 0.3 m/s. 식별 뒤 retrain 없음 | SOLO8(관절 8개), 어느 다리인지 이름을 붙이는지는 본문에 없음(확인 못 함) | backup은 정상 actuator 모델을 쓰므로 마비 다리를 모른다 |

Q별 정리:
- **Q1.** 세 갈래다. (i) 고장 DR로 학습한 policy 하나가 식별 없이 버틴다(ReLimb, DreamFLEX, AcL). (ii) 분류기가 전문 walker로 전환한다(Hou, MoE). (iii) Simplex나 학습한 위험 값으로 backup·recovery로 전환한다(Runtime Learning, ABS, Conformal). "식별 걷기를 따로 하고 그 뒤 retrain"하는 다리 로봇 연구는 찾지 못했다. 걷기를 멈추는 전략을 쓴 고장 연구도 찾지 못했다.
- **Q2.** 학습은 관절이나 다리 단위 고장 DR(토크 0까지, curriculum)에 privileged teacher 또는 고장 latent·head를 더한다. 고장 다리 isolation 속도는 ReLimb가 0.1 s 이력으로 충분하다고 보였다(더 긴 이력은 이득 없음). DreamFLEX는 6 frame이다. 나머지는 시간을 숫자로 보고하지 않는다.
- **Q3.** isolation하는 모든 방법은 **이름 붙일 class마다 같은 walker로 걸은 시뮬레이션 label 자료**로 분류기를 학습한다(DreamFLEX, MoE, ReLimb, Hou). 정상 자료만 쓰면 이상 검출까지만 되고 오경보가 크다(2604.03397). 몸 전체 actuator 저하와 한 다리 고장을 **경쟁하는 가설로 함께 둔 연구는 찾지 못했다.** ADAPT는 몸 전체 저하를 일반화 시험으로만, ReLimb는 약한 토크 상한 DR을 nuisance로만 둔다. 다리 고장이 all-joint로 읽힌 우리 결과는 이 패턴과 맞다. 보정 걷기에 그 class가 없었기 때문이다.

## (c) 판정: 방법 아이디어 하나

**가설 전체를 견디는 식별 전용 walker.** 식별 걷기를 하는 frozen walker(4-seed ensemble)를 판정 가설 전체에 걸친 DR로 다시 학습한다. 가설은 cap 0.28–0.90, 한 다리 K_p 0–0.75, 모든 관절 K_p 저하다. 이 walker의 목표는 성능이 아니라 넘어지지 않고 6 × 10 s 걷는 것뿐이다. residual model의 보정 걷기도 이 walker로 모든 가설 class에서 걷는다. 판정 규칙과 retrain은 그대로 둔다.
- 왜 줄어드는가: ReLimb에서 limp 관절은 신호 없이도 통과했고, DreamFLEX는 토크 0 관절에서 Go1으로 걸었다. 따라서 마비 다리에서 넘어지는 원인은 식별 방식이 아니라 walker의 DR 범위가 좁은 데 있다. 보정 자료에 다리 고장 걷기가 들어가므로 "all-joint로 잘못 읽음"도 같이 고쳐진다(Q3 패턴).
- switching(Simplex, Hou식 전환, planner로 넘기기)을 고르지 않은 이유: 지금 walker는 초당 약 3번 넘어지는데 순차 판정은 50-tick 블록 단위로 증거를 모은다. 트리거가 울리기 전에 이미 넘어진다. 또 backup 제어기마다 보정 자료를 따로 만들어야 한다.
- 가장 가까운 baseline: **DreamFLEX 2502.05817**(같은 Go1, 토크 0까지 관절 약화 DR, 6 frame에서 관절별 고장 벡터를 추정). 비교 방법: 같은 walker 위에서 DreamFLEX식 고장 벡터 head를 분류기로 쓰고 우리 순차 residual 판정과 비교한다. ReLimb는 "식별 없이 견딘다"는 근거로 인용한다.
- 신규성 공백: 기존 연구는 walker와 estimator를 한 policy에 묶고 거기서 끝난다. false alarm을 정하는 판정이 없고, 크기 식별(cap 0.30 대 0.40)과 그 뒤 retrain도 없다. "판정 전 넘어짐"이나 다리 고장 대 몸 전체 저하의 혼동을 보고한 연구도 없다. 우리 주장은 "식별 walker는 잘 걸을 필요가 없고 가설 전체에서 살아남기만 하면 된다. 성능은 retrain이 낸다"이다(설계 102 기록: 21 세션 합계 넘어짐이 크기 식별 뒤 retrain 6, 넓은 범위 policy 434).
- 위험: Hou("Mix" policy)와 MoE는 이질적인 고장을 한 policy에 섞으면 성능이 떨어진다고 보고한다. 넓힌 walker가 낮은 cap(0.28–0.38)에서 넘어지기 시작하거나 cap 판정 정확도가 떨어질 수 있다. 등록 때 cap 세션 넘어짐 0 유지와 cap class·false alarm 유지를 함께 판정 기준에 넣어야 한다. ReLimb는 policy 하나로 56개 class를 덮었으므로 반대 근거도 있다.

확인하지 못한 것: Hou의 생존율 수치와 검출 시간(그림만), DreamFLEX의 고장 뒤 추정 시간(그림만), ADAPT가 배치 때 d를 얻는 방법, MoE 고장 모델의 세부(토크 0인지), ABS와 Conformal의 본문(초록만).
