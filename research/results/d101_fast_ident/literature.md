# 설계 101 뒤 선행연구 확인: 조심스러운 정책이 고장을 거의 드러내지 않을 때 (2026-12-21, 등록 안 함)

질문: 설계 101에서 크기 읽기는 맞지만(평균 오차 0.03 이하), cap 0.43 nuisance 없음에서 고장 종류 판정이 실패했다. 이 조건에서 정책은 관절-tick의 4–7%만 상한에 닿고(MPPI planner는 12%), 모든 자료를 합친 J(가장 좋은 cap)/J(none) = 0.997, 가장 좋은 cap 대 다른 고장군 비 = 1.003이다. 0.48에서는 비가 1.000이다. 다음 단계 후보는 둘이다.
- 1안: 이 정책에 맞춘 무고장·다른 고장군 로그로 판정 임계값(받아들임 비, 여유, 최소 tick)을 false alarm 또는 혼동률 기준(예: 1% 이하)으로 다시 정한다.
- 2안: 같은 정책이 안전하게 따를 수 있는 짧은 command(속도 계단, 더 빠른 속도, 회전, 앉았다 서기)를 넣어 토크 요구를 올린다. 상한 도달이나 Fisher 정보를 최대로 하고 넘어짐 0을 제약으로 둔다(능동 고장 진단, 보조 입력 설계).

검색: arXiv 도구와 웹. 설계 99 목록(`research/results/d99_safe_ident/literature.md`)에 있는 SPI-Active 2505.14266, Miller 2504.17857, SimOpt 1810.05687, IDTD 2610.10905 등은 되풀이하지 않는다. 괄호 안은 읽은 깊이다. arXiv 번호는 모두 arXiv 도구로 제목·저자를 확인했다. DOI는 웹 검색으로 확인했고, 한 곳에서만 나온 DOI는 따로 표시했다.

## A. 능동 고장 진단(보조 신호 설계) 계열

1. **Heirung & Mesbah, "Input design for active fault diagnosis", Annual Reviews in Control 47:35–50, 2019. DOI 10.1016/j.arcontrol.2019.03.002** (리뷰 1장, 2.3절, 3.2절, 4.2절 본문 읽음)
   - 수동 진단의 약점을 직접 적는다. "feedback controllers … can mask the effects of faults"이고, 수동 fault-tolerant controller는 고장에 강건하도록 설계된 것이라고 한다. 예시는 브레이크 시험이다. 곧은 길에서 같은 속도로 달리면 브레이크 고장이 보이지 않고, 브레이크를 살짝 밟아야 드러난다. 보조 입력은 에너지 상한 또는 최소화, 입력·상태 제약, 안전 제약으로 묶는다. 진단 가능성(diagnosability)도 "제약을 어기지 않고 충분한 정보를 낼 수 있는가"로 정의한다.
   - 관련: **2안의 표준 근거**다. 1안은 리뷰에서 "주어진 자료를 분석하는 진단 알고리즘" 쪽이다. 리뷰는 자료에 고장 정보가 거의 없으면 알고리즘을 아무리 잘 만들어도 진단하지 못한다고 적는다.

2. **고전 계열 묶음** (리뷰를 통한 간접 확인 + 서지만. 원문 방법은 읽지 않음)
   - Nikoukhah, Automatica 34(11):1345–1358, 1998, DOI 10.1016/S0005-1098(98)00079-X. 정상 모델과 고장 모델 둘, 유계 외란을 두고 두 출력 집합이 겹치지 않게 하는 최소 보조 신호를 찾는다(보장형).
   - Scott, Findeisen, Braatz, Raimondo, Automatica 50(6):1580–1589, 2014, DOI 10.1016/j.automatica.2014.03.016. zonotope 집합으로 여러 고장 시나리오를 분리한다. 입력의 2차 비용을 최소화하고, 분리 제약과 함께 모든 시나리오에서 상태가 허용 다면체 안에 남는다는 robust 제약을 MIQP로 푼다.
   - Raimondo, Marseglia, Braatz, Scott, Automatica 74:107–117, 2016, DOI 10.1016/j.automatica.2016.07.033. 같은 방식을 set-valued observer로 closed-loop에서 갱신한다.
   - Esna Ashari, Nikoukhah, Campbell, "Effects of feedback on active fault detection", Automatica 48(5):866–872, 2012, DOI 10.1016/j.automatica.2012.02.020. 리뷰의 요약에 따르면 유한 horizon에서 feedback은 보장 진단에 필요한 최악 입력 에너지를 줄이지 못하고, 시험 중 제어 비용만 줄인다.
   - Šimandl & Punčochář, Automatica 45:2052–2059, 2009, DOI 10.1016/j.automatica.2009.04.028(DOI는 집계 사이트 한 곳에서만 확인). 제어와 능동 검출을 하나의 확률 최적 제어로 묶고, 가중치 하나로 "제어만", "검출만", "둘 다"를 잇는다.
   - 관련: 2안의 형태(보조 입력은 작게, 안전 제약은 모든 고장 가설에서 robust하게)를 준다. Esna Ashari 결과는 강건한 feedback 정책을 그대로 두면 보조 입력이 필요한 크기가 줄지 않는다는 뜻으로 읽힌다(조사자 해석).

3. **Münster, Brøndt, Al Ahdab, Gres, Biscio, Wisniewski, "Input design for maximizing statistical detection of parametric faults in linear discrete-time systems", arXiv 2611.36116** (서론, 3.2절, 4절 앞부분 읽음)
   - 매개변수 고장을 GLR 검정으로 판정한다. 통계량은 H0에서 중심 χ², H1에서 비중심 χ²를 따른다. 임계값 T를 고정하면 검출 확률은 비중심도 λ = Δθᵀ G_k Δθ에 따라서만 오른다. G_k는 고장 민감도가 쌓인 정보 행렬이라 입력이 정한다. 그래서 입력 노름 상한 아래에서 후보 고장들 가운데 최소 기대 λ를 최대화하는 입력을 설계한다(offline, receding horizon, shrinking horizon 세 가지).
   - 관련: **1안과 2안의 역할을 수식으로 나눠 준다.** 임계값(1안)은 false alarm 쪽에서 정해지고, 같은 λ 안에서 ROC 위의 위치만 바꾼다. λ를 키우는 것은 입력(2안)뿐이다. 서론도 "low sensitivity to faults under the available excitation"을 수동 검정의 실패 이유로 든다. 우리 J(c) 비가 GLR 통계량과 같은 꼴이라는 대응은 조사자 해석이다. 실험은 단순 기계 시스템 시뮬레이션뿐이다.

4. **Sun, Li, Motchon, Shao, Xiang, "A Framework for Guaranteed Active Fault Diagnosis with Applications to Aircraft Systems", arXiv 2611.07320** (3.2절, 3.3절 읽음)
   - 정상 비행 제어기가 내는 입력은 "typically not discerning"이라고 적는다. 보조 입력은 정상 비행 방해 L을 최소화하되 모드 쌍마다 분리 지표 Δ가 잡음 상한 합보다 크도록 설계한다. 늘 넣지 않고, 수동 Bayes 모드 확률의 최댓값이 p̄ 이하로 애매할 때만 켠다.
   - 관련: 2안. 특히 **"애매할 때만 들뜸"** 구조가 우리 순차 판정에 바로 맞는다. 수동 판정이 정해지지 않은 세션에서만 짧은 기동을 넣는 식이다.

5. **Ni, Ornik, Chou, Coogan, "Safe, Real-Time Active Model Discrimination and Fault Diagnosis for Nonlinear Systems via Differentiable Reachability", arXiv 2606.19590** (문제 설정, 5.1절, 6.3절 quadruped 읽음)
   - 후보 모델(정상, actuator 고장, sensor 고장)마다 도달 가능 출력 집합의 겹침 부피를 줄이는 output-feedback 정책을 미분 가능한 interval reachability로 최적화한다. 상태·입력 안전 제약은 모든 후보 모델에서 robust하게 지킨다. Unitree Go2 실기에서는 고수준 SDK 속도 command를 입력으로 둔 평면 모델을 쓴다. actuator 고장은 command 효율 감소(θ_a ∈ [0,1])이고, sensor 고장은 "excited only when a turn is commanded"라서 회전 기동으로 구별한다. 안전 제약은 장애물 회피이고 2 s 안에 분리한다.
   - 관련: **2안을 다리 로봇에 이미 적용했다(신규성 위험).** 다만 고장은 몸통 속도 수준이고 관절 토크 상한이 아니다. 안전은 충돌 회피이고 넘어짐이 아니다. 고정된 locomotion 제어기 위에서 command만 바꾼다는 점은 우리 2안과 같다.

## B. 정상 자료로 임계값을 정하는 검정

6. **Murguia & Ruths, "Characterization of Model-Based Detectors for CPS Sensor Faults/Attacks", arXiv 1710.04407** (초록, 3장 CUSUM 조정 읽음)
   - CUSUM의 bias b는 무고장 잔차의 통계에서 고른다. b가 너무 작으면 무고장에서도 통계량이 커져 false alarm이 생기고, 너무 크면 고장을 숨긴다. b를 고른 뒤 원하는 false alarm률에 맞춰 임계값 τ를 정한다. 그다음 탐지기를 울리지 않고 넣을 수 있는 최대 상태 저하(드러나지 않는 공격의 상한)를 구한다.
   - 관련: **1안의 표준 절차**다. 임계값을 그 제어기의 무고장 자료에서 false alarm률로 정한다. 동시에 한계도 보인다. 효과가 무고장 변동 안에 머무는 고장은 임계값을 어떻게 잡아도 보이지 않는다. 0.48의 비 1.000이 이 경우다(조사자 해석).

7. **Stewart-Height, Jahagirdar, Matni, "Learning-Based Fault Detection for Legged Robots in Remote Dynamic Environments", arXiv 2604.03397** (실험 절 읽음)
   - Minitaur 다리 하나가 없어진 고장을 autoencoder 재구성 오차로 찾는다. 임계값은 학습 자료 오차의 μ + xσ이고, x는 손으로 골랐다. 무고장 표본의 약 16%를 고장으로 잘못 표시한다.
   - 관련: 다리 로봇에서 1안 방식(정상 자료로 임계값)을 쓴 예다. 다만 고장이 커서 늘 드러나는 경우라 약한 들뜸 문제는 다루지 않는다.

## C. 정책이 고장 정보를 줄이는 문제(다리 로봇)

8. **Margolis, Fu, Ji, Agrawal, "Learning to See Physical Properties with Active Sensing Motor Policies", arXiv 2311.01405** (3.1절 결과, 부록 보상표 읽음)
   - 적응을 잘하는 정책(추정값을 관측하는 Passive-SE)일수록 마찰 추정 오차가 더 크다. 저자들의 설명은 이렇다. 두 마찰이 구별되려면 미끄러짐이 달라야 하는데, 적응을 잘하는 정책은 미끄러짐을 피하므로 관측 가능성이 떨어진다. 대책으로 추정 오차를 보상 항(가중치 −0.3)에 넣어 정책을 다시 학습했다. 그러자 발을 끄는 탐색 동작이 저절로 생겼고, 실기 마찰 추정이 dynamometer 측정값에 더 가까워졌다.
   - 관련: **"조심스러운 정책은 고장을 거의 드러내지 않는다"를 다리 로봇에서 직접 보인 결과다.** 대책은 2안 방향이지만 command가 아니라 정책 자체를 다시 학습한다. 우리는 정책을 고정하므로 command 쪽(2안)이 더 가깝다.

9. **Chen, Pastore, Roncone, Schwager, "World-Model-Based System Identification and Adaptive Humanoid Control", arXiv 2612.25700** (3.3절 곡률, 4장 "Effect of the motion", "Parameter coupling", "Detecting unreliable estimates" 읽음)
   - 배포 정책의 rollout으로 world model 입력(DR 매개변수)을 기울기로 맞춘다. 각 매개변수의 정확도는 해당 관절이 얼마나 들뜨는지를 따라가고, 어떤 동작이냐가 어떤 매개변수를 식별할지 정한다. 약하게 들뜬 매개변수는 자료를 5 s에서 20 s로 늘려도 좋아지지 않는다. 두 매개변수의 민감도가 비례하면(민감도 코사인 γ) 자료를 늘려도 따로 식별되지 않는다. 손실 곡률로 믿을 수 없는 추정을 표시한다. 표에는 Kp와 motor offset이 있고 토크 상한은 없다.
   - 관련: 2안 근거. 우리 cap 대 Kp 고장군 여유 1.003은 결합(coupling) 문제로 읽을 수 있고, 이 논문에 따르면 같은 동작에서 자료를 더 모아도 풀리지 않는다. 동작을 바꿔야 한다(조사자 해석). 곡률·결합 지표는 1안을 할 때 "판정 보류" 규칙으로 빌려 쓸 수 있다.

10. **Bittencourt, Axelsson, Jung, Brogårdh, "Modeling and Experiment Design for Identification of Wear in a Robot Joint Under Load and Temperature Uncertainties Based on Friction Data", IEEE/ASME T-Mech 19(5):1694–1706, 2014. DOI 10.1109/TMECH.2013.2293001** (초록만)
    - 산업용 로봇 관절 마모를 일상 동작이 아니라 전용 일정 속도 시험으로 추정한다. 부하·온도의 영향이 마모보다 커서, 편향 없는 추정을 위해 시험 속도 점을 최적으로 고른다.
    - 관련: 2안의 산업 선례(정해진 진단 동작 + 실험 설계). 다리 로봇은 아니다.

## 판정 (등록 안 함)

- "조심스러운 정책이 고장을 거의 드러내지 않는다"는 문제에 대해 문헌은 **2안**을 지지한다. 근거는 셋이다. (a) 리뷰와 항공기 논문은 feedback과 강건 제어기가 고장을 가리는 것을 수동 진단 실패의 대표 원인으로 들고, 보조 입력을 표준 대책으로 둔다(Heirung & Mesbah, Sun 외). (b) GLR 분석에서 임계값은 false alarm만 정하고 검출력은 입력이 만드는 비중심도로 정해진다(Münster 외). (c) 다리 로봇에서 적응을 잘하는 정책일수록 관측 가능성이 떨어지고(ASMP), 약하게 들뜬 매개변수나 결합된 매개변수는 자료를 늘려도 풀리지 않는다(WMsysID).
- 1안은 버릴 일이 아니라 2안 안에 들어가는 부품이다. 어떤 능동 판정이든 그 정책과 그 command에서 얻은 무고장·다른 고장군 로그로 임계값을 정해야 한다(Murguia & Ruths 절차). 1안만으로는 0.48(비 1.000)을 풀 수 없고, cap 대 Kp 결합(1.003)도 풀린다는 근거가 없다. 0.43에서 300/300 세트가 cap을 고르는 것을 보면 1안만으로 0.43은 통과할 수도 있다. 다만 0.48은 문헌상 수동으로는 어렵다.
- 설계로 옮길 점(조사자 추론): 수동 순차 판정을 먼저 돌리고, 정해지지 않을 때만 짧은 고토크 기동을 넣는다(Sun 외의 trigger 방식). cap이 낮으면 수동으로 이미 판정되므로, 기동은 주로 cap이 높아 안전 여유가 있는 세션에 들어간다. 기동의 안전은 가장 낮은 cap 가설(0.30)과 nuisance에서 넘어짐 수로 확인한다(Ni 외, Scott 외의 "모든 가설에서 robust 제약"에 대응). 기동 중 속도 추종 오차도 상한 신호가 될 수 있다.

## 신규성 위험

- 2안: 개념은 이미 나왔다. command만 골라 고정 locomotion 정책을 들뜨게 하는 식별(SPI-Active 2505.14266, 정상 Go2, 토크 포화 매개변수 포함, 설계 99 목록)과 Go2 실기에서 안전 제약을 둔 능동 고장 진단(Ni 외 2606.19590, 몸통 속도 수준 고장, 회전 기동)이 있다. 아직 보지 못한 것은 이 조합이다. 관절 토크 상한(요구가 상한을 넘을 때만 보이는 검열형 고장) + 조심스러운 정책이 상한 도달을 줄인다는 측정(4–7% 대 12%) + 식별 중 넘어짐 수 + 식별 뒤 재학습. 이 조합을 다룬 논문은 찾지 못했다.
- 1안: 다리 로봇에서 정상 자료 기반 임계값은 흔한 공학 단계다(2604.03397). 신규성으로 내세울 것은 아니지만 겹칠 위험도 작다.
