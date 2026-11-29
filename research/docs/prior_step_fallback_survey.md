# 문헌조사: 에피소드 안 넘겨받기 (설계 18 뒤, 2026-11-29)

> 하위 agent가 쓴 조사 원문(영어)이다. 2203.02638, 2601.19612, 2603.17092의 ID·제목과 SLowRL 표 I은 직접 확인했다. 표 I과 본문이 jump의 FFT w safety 값에서 다르다(표 17.5, 본문 27). 나머지 인용은 하위 agent의 읽기 깊이 표시를 따른다.

# Survey: step-level fallback to a frozen pretrained agent during online fine-tuning (2026-11-29)

No GPU used. Nothing in /home/rml/tdmpc2 was modified. About 25 arXiv searches. Every arXiv ID below was checked against its title with get_abstract or an exact-title search. "Body" means I read the method section (and the named sections) through the arXiv tools. "Partial" means I only read passages found by text search. "Abstract" means abstract only. Before citing any of these in the paper, re-check the venue and the final version (none of the venues were checked here).

## 0. Short answer

1. **Is it already published?** Mostly yes, in pieces. A per-step switch from a learner to a fallback during online learning, with a penalty on the switch, already exists for real quadrupeds (Yang et al. 2203.02638; SLowRL 2603.17092). Falling back to the *sim/shifted-dynamics prior policy itself* under a dynamics mismatch, with a model-based learner, exists too (SOOPER 2601.19612). Per-step selection between a frozen pretrained policy and a new policy exists as well (PEX 2302.00935). I did not find a paper with all of the following: (i) the same pretrained agent is both the learner's initialization and the fallback, (ii) both are MPPI-style planners over a learned latent world model (TD-MPC2), (iii) the cost is fallen time under a dynamics shift. That gap is a combination, not a new mechanism. The novelty claim for the switch itself would be weak.
2. **Trigger signals.** The papers use five kinds: a hand-designed state set, a learned failure critic, the backup's own Q (advantage), learner/backup action disagreement, and ensemble uncertainty. Only the hand-designed state trigger needs neither failure labels nor a critic that stays calibrated after the shift. Two of our own findings argue against the other kinds: the value-residual signal is unreliable on walker, and disagreement must grow while the learner adapts. A state trigger works only for fall-type costs. It cannot see walker's low-return dip.
3. **Does frequent switching cause problems?** Yes, and the literature names the failure modes and the fixes. If takeover is free to the learner, it learns to lean on the fallback (EGPO 2110.06831: without intervention minimization, success 0.00 and return 38 vs 388). A learner trained under a shield can be safe in training and unsafe alone (SAILR 2106.09110 §5.2). Naive switching chatters and hinders exploration (Yang §IV-B). A gait mismatch at the switch causes wiggling and extra falls (Yang §VI-B). The task policy needs special handling of the executed-vs-proposed action (Recovery RL 2010.15920 §IV-B). Opposite evidence: dense, short takeovers teach better than long, sparse takeovers (HACO 2202.10341 ablation). That favours step-level over episode-level switching.
4. **Recommendation (one).** Step-level fallback is the right next step for the cost that design 18 actually lost on: probe episodes, and long lying stretches on quadruped. It should be a **fall-triggered get-up handover**, not a value-gated or PEX-style selector. Predicted result: it beats RAW in fallen time on quadruped and only ties on walker. Section 5 gives the reasons and the mandatory parts.

## 1. Per-paper extraction

### 1a. Switching and selection between an old and a new policy (offline-to-online)

**PEX, Policy Expansion (Zhang, Xu, Yu 2023), arXiv 2302.00935 — body (§4.1, A.2, A.10, §6.4, §7).**
- Mechanism: the offline policy pi_beta is frozen, and a new policy pi_theta is added. At every step each policy proposes one action. One shared critic Q_phi scores both, and the action is sampled from softmax(Q/alpha) (Eq. 5–6). That Q_phi is transferred from offline training and then trained online on offline + online data. All transitions go to one buffer, and only pi_theta and Q_phi update.
- What it needs: one Q that is correct for both actions in the current dynamics. The paper does not discuss a wrong Q. The temperature is inherited from IQL (inverse temperature 3 for locomotion, A.6–A.7). The authors say it is "impractical to tune for each task".
- Limitations stated (§7): parameter growth only. Failure from a mis-calibrated Q is not discussed.
- Safety measured: no. Return only. Policy usage plots exist (A.10, Fig. 11).
- For us: the consensus planner of designs 06/11/17 is already a per-step selector that is more conservative than PEX (min of the two normalized scores instead of a softmax on one Q). It recovered 5 of 7 collapsed checkpoints. A PEX selector would use either the learner's Q, which is the thing being exploited during the dip, or the frozen Q, which is biased under the shift (walker AUROC 0.82). I see no reason to expect PEX to beat consensus.

**JSRL, Jump-Start RL (Uchendu et al. 2022), arXiv 2204.02372 — body (§4.1, §4.2, §5.4, §7).**
- Mechanism: in each episode the guide policy acts for the first h steps and then the exploration policy acts to the end. h starts at the full horizon and shrinks when the combined policy's evaluation passes a threshold (curriculum), or it is drawn at random (JSRL-Random).
- What it needs: a return evaluation of the combined policy. No critic or safety signal.
- Limitations (§7): bias from the guide, and safety of the guide in risky domains. §4.1 states that guide data is out of distribution for the exploration policy, so control should move to it gradually. §5.4: random switching does as well at convergence. The benefit comes from good visited states, not from the curriculum order.
- Safety measured: no.
- For us: the direction is backwards. The learner acts last, so a learner that falls after the switch lies until the episode ends. This is also a fixed-schedule prescription, like the matched-time arm in design 18.

**WSRL (Zhou et al. 2024), arXiv 2412.07762 — body (§4, App. E partly, App. F).**
- Mechanism: K = 5,000 warm-up steps with the frozen pretrained policy, then ordinary high-UTD online RL with no offline data.
- App. F: freezing the policy for 10k or 30k steps while only Q trains **does not prevent the dip**. The dip comes when the policy is unfrozen. App. E (citing their ref. [58]): a no-retention fine-tuner whose performance never drops at first is impossible in general.
- For us: RAW already has a 5,000-step frozen-planner seed (design 18 §2). Literature that attacks the dip from the learning side says the dip is hard to remove with schedules alone. This supports protecting the *behaviour* during the dip, not only the learner.

### 1b. Safety fallback and recovery during RL

**Recovery RL (Thananjeyan et al. 2021), arXiv 2010.15920 — body (§IV, ablation passages of §V).**
- Mechanism: a safety critic Q_risk (discounted probability of a violation) is trained on offline data that contains violations, then updated online. If Q_risk(s, a_task) > eps_risk, the recovery policy's action is executed instead (Eq. IV.3). This check runs at every step, so control returns as soon as the risk drops.
- Learning: the task policy is trained on the *proposed* action relabelled onto the executed transition, (s, a_task, s', r) (§IV-B). Without that relabelling, "Recovery RL achieves very poor performance as it rarely achieves task successes", because the task policy keeps proposing the same unsafe actions.
- What it needs: offline data labelled with violations (it works with as few as 1,000 transitions) and a calibrated Q_risk.
- Safety measured: cumulative violations against cumulative successes. Abstract: a trade-off 2–20× better in simulation and 3× better on the physical robot.
- Independent failure report: in Yang et al. §VI-B, Recovery RL's sim-pretrained critic was too conservative on the real robot. π_safe ran 75.6% of steps in the first update, against 6.8% for Yang's method. Its critic also "cannot predict the cost violation well" in catwalk.
- For us: relabelling is **wrong for a world-model learner**, because the dynamics model would learn (s, a_task) → s', which never happened. TD-MPC2 must keep the executed actions for the model. The learning signal has to be a reward or termination change instead (as in Yang, SAILR, TS2C and SOOPER).

**Leave No Trace (Eysenbach et al. 2018), arXiv 1711.06782 — body (§4.1, §4.4, §7).**
- Mechanism: before each forward action, the reset policy's Q must approve it. If Q_reset(s, a) < Q_min, the episode aborts early and the reset policy takes over. With a Q ensemble the abort can be optimistic, realist or pessimistic.
- What it needs: a reset reward and a learned reset Q. No separate violation labels, but recoverability must be learned from experience.
- Limitation (§7): "We cannot learn to avoid a dangerous state until we have visited that state." Simulation only.
- Safety measured: number of manual (hard) resets.

**Yang et al., "Safe RL for Legged Locomotion" (2022), arXiv 2203.02638 — body (§IV-A–C, §VI-B).**
- Mechanism: a hand-designed safety trigger set C_tri (states near a fall that π_safe can still save) switches control to a safe recovery policy. Control returns only when a w-step rollout of the learner through approximate dynamics stays out of C_tri (Eq. 2, "reachability criteria"). Stored data is (s, a_learner, r − z) with z = 1 when π_safe acted. The learner's proposed action is kept, with a penalty, "treating π_safe as part of the environment" (§IV-C). Terminating the episode on trigger is named as an alternative.
- What it needs: a hand-designed trigger set, a recovery controller and rough analytic dynamics. No learned critic and no violation labels.
- Reported problems:
  - §IV-B and Fig. 2: naive switching on C_tri "may cause frequent switch… which hinders policy exploration and impacts learning efficiency".
  - §VI-B: when the learned gait differs from the recovery gait (pacing), the switch "creates a sudden change of the gait… causes a wiggling movement", and falls are higher. Falls were 9.50% of trajectories for pacing and 7.19% for two-leg balance, against 2.46% for catwalk (13,600 training trajectories).
  - A larger w gives fewer falls but more π_safe use and lower reward. A stricter C_tri gives fewer falls but more π_safe use.
- Safety measured: yes. On the real A1: zero falls in 45 min (efficient gait) and 29 min (catwalk), and fewer than 5 falls in 28 min (two-leg balance). π_safe use fell from about 20% to about 0% over training (efficient gait).
- For us: this is the closest mechanism on legged robots. Differences: the recovery policy is a separate controller, not the pretrained agent. The learner is model-free (one two-leg task starts from a sim-pretrained policy). The new conditions are new tasks, not a dynamics shift. There is no world-model learner.

**SOOPER, "Safe Exploration via Policy Priors" (Wendl et al. 2026), arXiv 2601.19612 — body (§4, §5).**
- Mechanism: the learned policy acts until c_{<t} + γ^t Q_c^prior(s_t, a_t) ≥ d, where c_{<t} is the realized discounted cost so far and Q_c^prior is a *pessimistic* cost Q of the prior policy with an ensemble-σ bonus. At that point the conservative prior policy takes over (Thm 1, Alg. 1). For learning, the planning MDP makes that step **terminal**, with terminal reward equal to the prior's pessimistic return value (Eqs. 6–7). The learner therefore "pays" for a takeover exactly what the prior would earn from there. All real transitions train the dynamics ensemble (model-based, MBPO-style).
- What it needs: a cost function, a calibrated probabilistic dynamics ensemble, and the prior's cost and reward values (learned).
- Setting: prior policies are trained under shifted dynamics, then learning continues on the true dynamics (RWRL, SafetyGym, RaceCar). One real RaceCar run starts from a prior derived from a first-principles simulator. This is **the closest published match to our setting**: sim/shifted-dynamics prior as the fallback, a model-based learner, and a dynamics mismatch. Differences: the cost is a constraint budget, not falls or lying time. The trigger needs a calibrated uncertainty, which our latent model does not have. The learner and the prior are different policies (no shared initialization). Exploration uses intrinsic rewards.
- Safety measured: the largest cumulative cost during training stays under budget in all tasks.

**SAILR, "Safe RL Using Advantage-Based Intervention" (Wagener, Boots, Cheng 2021), arXiv 2106.09110 — body (§3, §5.2).**
- Mechanism: intervene when Q̄(s, a_learner) − Q̄(s, μ) > η, where Q̄ is the *backup policy's* cost Q. That is, intervene when the learner's action is worse for safety than what the backup would do. From the learner's view, an intervention is a transition to an absorbing state with reward −1 (surrogate MDP, Fig. 1). An admissible rule guarantees the shielded policy is as safe as the backup. Performance bias is ∝ P(intervention)/(1 − γ).
- §3.1: rules based on Q values instead of advantages (Recovery RL, LNT, SQRL) "can be overly conservative".
- §5.2 (half-cheetah): a heuristic rule (predicted height) had **zero violations in training but was "consistently unsafe in deployment"**, because the intervention set was not "partial". The MPC backup with a model-based cost Q was safe in deployment. A sampling-MPC backup is the closest analogue to a frozen TD-MPC2 planner.
- What it needs: a cost Q of the backup that is valid on the learner's actions.

**Neural Simplex Architecture (Phan et al. 2020), arXiv 1908.00528 — partial (intro, switching passages, case studies).**
- Mechanism: a verified backup controller takes over when the neural controller's action leaves the backup's recoverable region (forward switching condition, FSC). Control is switched back when a model simulation of the neural controller for T steps (T = 10 in the artificial pancreas study) shows no FSC. The neural controller is retrained online with a large penalty on FSC actions (rover: −20,000).
- What it needs: a known plant model and a certified recoverable region.

**SQRL, "Learning to be Safe" (Srinivasan et al. 2020), arXiv 2010.14603 — partial (§5 passages).**
- A safety critic is pre-trained with failures in a source task or environment, then used to restrict actions while fine-tuning on a target task. Domains include quadruped falls. Assumption 3 requires the pre-training data to cover the states and actions seen in fine-tuning. That is exactly what a dynamics shift breaks.

**FARL, Failure-Aware RL (Li et al. 2026), arXiv 2601.07821 — body (§IV-A, §IV-B).**
- Mechanism: a TD-MPC-style latent world model gets an extra constraint head. It is trained on task demonstrations plus **failure demonstrations**. The task policy is rolled forward H steps in the latent model. If the predicted discounted constraint is above ε_safe, a frozen offline recovery policy acts (Eq. 12). Real-world manipulation.
- Reported effect (abstract): 73.1% fewer intervention-requiring failures and +11.3% performance.
- For us: architecturally the closest trigger (a world-model rollout). But it needs failure labels, and its model is not the one being exploited.

**SLowRL (Daneshmand et al. 2026), arXiv 2603.17092 — body (§IV-C, §V-B, §VII).**
- Mechanism: a sim-pretrained PPO locomotion policy is fine-tuned on a real Go2 with LoRA (rank 1 is enough). A discrete safety trigger (pitch/roll limits) hands control to a task-agnostic recovery policy, trained in sim with domain randomization, that returns the robot to a standing state.
- Reported effect (Table I, 4 seeds, falls or crashes during training):
  - Full fine-tuning without safety: 14.25 (trot), 69.0 (jump).
  - Full fine-tuning **with** the recovery trigger: 7.5 (trot), 27 (jump).
  - SLowRL: 0 (trot), 0 (jump).
  - The authors credit the low-rank update space ("filters out destabilizing gradient directions"), not the trigger.
- Limitation (§VII): the safe region is hand-designed, because "learning this safety manifold purely in simulation is often ineffective due to a significant critic mismatch".

**Smith et al., "Legged Robots that Keep on Learning" (2021), arXiv 2110.05457 — partial (§IV passages, §VI-B).**
- A sim-pretrained recovery policy resets the robot *between* episodes during real-world fine-tuning. The replay buffer is reset because the dynamics differ. The recovery policy was 100% successful. It is not a within-episode fallback.

### 1c. Interactive imitation / human-in-the-loop takeover (gate designs and intervention-as-signal)

**SafeDAgger (Zhang & Cho 2016), arXiv 1605.06450 — partial (§3.1–3.2).**
- A learned classifier predicts whether the novice deviates from the reference policy (action error above a threshold) and hands control to the reference. Labels are the reference's actions. No safety outcome is used.

**EnsembleDAgger (Menda et al. 2018), arXiv 1807.08364 — partial (§III).**
- The novice acts only if (a) its action is close to the expert's and (b) the novice ensemble's variance ("doubt") is low. They report that the doubt rule alone trains a better novice for the same safety compromise.

**ThriftyDAgger (Hoque et al. 2021), arXiv 2109.08273 — body (§4.2–4.4).**
- Switch to the supervisor if novelty (ensemble action variance) > δ_h or risk = 1 − Q_G(s, π_r(s)) > β_h. Q_G is a learned goal-reaching Q, trained on offline and intervention data.
- Return control when the action discrepancy is < δ_r and the risk is < β_r, with **β_r < β_h (hysteresis)** to reduce context switches.
- Thresholds are quantiles chosen to meet an intervention budget α_h (§4.4).

**EGPO (Peng et al. 2021), arXiv 2110.06831 — partial (§3.3, §5.3, Table 2).**
- The expert takes over when the agent's action has low probability under the expert. A Lagrangian constraint limits intervention frequency.
- §3.3: without it, "the learning policy is prone to heavily rely on the guardian. It deceives guardian mechanism by always taking dangerous actions so the guardian will take over all the time." Table 2(b), no intervention minimization: return 38.31 and success 0.00, against 388.37 for full EGPO.
- §5.3: a premature expert gives "chaotic intervention signals".

**TS2C, Guarded Policy Optimization (Xue et al. 2023), arXiv 2303.01728 — body (§3.1–3.3, §4.3, limitations).**
- Value-based intervention: the teacher intervenes if V^t(s) − E_{a~π_s} Q^t(s, a) > ε₁, or if the teacher-Q ensemble variance on the student action is > ε₂ (Eq. 9). Thm 3.4: the behaviour return is ≥ J(teacher) − (1 − β)ε/(1 − γ), so a sub-optimal teacher does not cap the student, unlike action-disagreement gating (§3.2 overtaking example).
- Thm 3.2: the state-distribution gap between behaviour and student grows with the intervention rate β. So they add a penalty λ on the transition just before each intervention.
- The teacher Q is trained on teacher rollouts *in the target environment* during warm-up. There is no dynamics shift.

**HACO (Li, Peng, Zhou 2022), arXiv 2202.10341 — partial (§3 algorithm, §4.3 ablation, §4.1 safety).**
- A human takes over. The cost is applied only on the first takeover step. The model is reward-free: a proxy Q favours human actions, and an intervention Q is minimized.
- Training-time violations: 30.14 in total, "two orders of magnitude" below RL baselines.
- Ablation: **dense, short interventions trained better than sparse, long takeovers**.

**PVP (Peng et al. 2025), arXiv 2502.03369 — partial (intro, §4 passages).**
- Same family. Human actions are labelled with high proxy Q, intervened agent actions with low proxy Q, and TD propagates the labels.

**RLIF (Luo et al. 2023), arXiv 2311.12996 — body (§4, §5.1, §7, results table).**
- Reward is −1 on the transition just before an intervention and 0 otherwise (no task reward). The expert may act for a few steps and then hand back. All data goes to an off-policy learner (RLPD).
- The intervention decision must correlate with sub-optimality. Random interventions do much worse: adroit-pen with a ~90% expert gives 42.87 against 88.47 for value-based intervention.
- Limitation (§7): the learner must cope with the off-policy/on-policy mix. Safety of online exploration is left for future work.

### 1d. Abstract only (no claims beyond the abstract)

- Sim-to-Lab-to-Real 2201.08355 (shielding with sim-trained safety critic and backup).
- Dynamic Model Predictive Shielding 2405.13863.
- Safe RL via Shielding 1708.08611.
- Josifovski et al. 2503.10949 (safe continual adaptation after sim2real).
- SEVI 2610.31829 (evidential safety critic and recovery policy, distribution-shifted conditions).
- FOSP 2407.04942.
- Policy Decorator 2412.13630 (bounded residual refinement).

## 2. Q1 — Is step-level fallback with a frozen pretrained agent published for our setting?

Closest papers, ordered by distance to our setting:

| Paper | Fallback is the pretrained agent? | Learner type | Dynamics shift? | Trigger | Learner pays for takeover by | Falls/violations measured |
|---|---|---|---|---|---|---|
| SOOPER 2601.19612 | yes (prior trained on shifted dynamics or sim) | model-based (MBPO-style) | yes | realized cost + pessimistic prior cost Q > budget | termination with prior's pessimistic value | max cumulative cost ≤ budget, all tasks |
| Yang et al. 2203.02638 | no (separate recovery controller) | model-free | no (new tasks) | hand-designed near-fall state set; hand-back via w-step rollout | r − 1 on every fallback step, proposed action stored | 0 falls in 45 + 29 min real |
| SLowRL 2603.17092 | no (separate sim recovery policy) | PPO + LoRA | sim→real | pitch/roll limits | none stated | 0 vs 7.5 / 27 (full fine-tuning + trigger) |
| PEX 2302.00935 | yes (frozen offline policy) | model-free | no | per-step softmax over one shared Q | none (both actions in one buffer) | no |
| SAILR 2106.09110 | backup policy (can be MPC) | model-free | no | advantage under backup's cost Q | absorbing state, −1 | yes, orders of magnitude fewer |
| FARL 2601.07821 | no (separate offline recovery policy) | PPO; TD-MPC-style safety model | no | H-step latent rollout of constraint head | none stated | −73.1% failures |

Differences that remain for us:
- The same TD-MPC2 checkpoint is both the learner's initialization and the fallback.
- Both are MPPI planners on latent models.
- The cost is fallen time, not a constraint budget.
- The trigger has to work without failure labels and without a calibrated uncertainty.

This is a defensible *application* gap but not a mechanism gap. A reviewer will cite Yang 2022 and SOOPER. The earlier internal survey (prior_collection_cost_survey_ko.md §3) reached a similar view.

## 3. Q2 — Trigger signals and which could work for us

| Trigger family | Papers | Needs | Fits us? |
|---|---|---|---|
| Hand-designed state set (orientation, height, "fallen") | Yang §IV-A; SLowRL §IV-C; NSA (recoverable region) | domain knowledge only | **Yes for fall-type cost.** DMControl quadruped and walker expose upright/height. No critic, so the walker AUROC 0.82 problem does not apply. Cannot see a low-return dip. |
| Learned failure critic (Q_risk, reset Q, goal Q, constraint head) | Recovery RL; LNT; SQRL; ThriftyDAgger; FARL | failure-labelled data; calibration in target dynamics | Weak. Sim-trained critics mis-transfer (SLowRL §VII; Recovery RL in Yang §VI-B: 75.6% fallback use). SQRL's coverage assumption breaks under a shift. |
| Backup's own Q / advantage of learner action | SAILR; TS2C; RLIF value-based | backup Q valid on learner's actions in the current dynamics | Weak for us. It is our frozen Q, which designs 15 and 17 found biased under the shift (walker 0.82). Same failure mode as the value-residual signal. |
| Action disagreement | SafeDAgger; EnsembleDAgger; EGPO; TS2C T_action | nothing learned | No. The learner must diverge from the frozen agent to adapt. TS2C §3.2 shows that disagreement gating caps the student at a sub-optimal teacher. |
| Ensemble variance / novelty | EnsembleDAgger; ThriftyDAgger; LNT §4.4; TS2C ε₂; SOOPER σ | an ensemble whose spread tracks error | Uncertain. TD-MPC2 has a 5-member Q ensemble, but design 15 (Q-spread direction) should be checked before relying on it. Not a dynamics ensemble. |
| World-model rollout of the learner's plan | Yang (hand-back), NSA (hand-back), FARL (trigger) | a trustworthy model | Not as a trigger: during the dip the learner's model is the one being exploited. Possibly as a hand-back check, but a time-based hysteresis is safer. |
| Random | RLIF baseline | — | Control arm only (RLIF: 42.87 vs 88.47). |

Conclusion: given our walker finding, the only trigger whose reliability does not depend on a value estimate is the observable fall state. That trigger is matched to the quadruped diagnosis: few falls but long lying, and the frozen agent gets up. It is not matched to the walker diagnosis: a low-return dip, with the frozen agent falling as often as RAW.

## 4. Q3 — Evidence that switching itself causes problems

- **Learner leans on the fallback if takeover is free.** EGPO §3.3 and Table 2(b): success 0.00 without intervention minimization. For TD-MPC2 the route is concrete: the Q target at the fall-onset state bootstraps through the frozen agent's get-up segment, so falling looks cheap. Fix used in the literature: a penalty on the pre-takeover step (RLIF, TS2C, HACO, Yang r − z) or termination at the switch with a fixed or prior value (SAILR −1 absorbing; SOOPER prior's pessimistic value).
- **Safe in training, unsafe alone.** SAILR §5.2: a heuristic intervention gave zero training violations and was consistently unsafe in deployment. LNT §7: a learner cannot learn to avoid a state it never experiences. So **learner-alone evaluation is mandatory** (design 18 already has it).
- **Chattering.** Yang §IV-B and Fig. 2: a naive state trigger causes frequent switches and hurts exploration. Fixes: hand back only after a check (Yang reachability, NSA T-step simulation) or with hysteresis (ThriftyDAgger β_r < β_h).
- **Discontinuity at the switch.** Yang §VI-B: a gait mismatch between learner and recovery policy causes wiggling and more falls. This is a motion-quality cost, so the project's smoothness and effort metrics must be measured around switch points.
- **Executed vs proposed action.** Recovery RL §IV-B: without relabelling, the task policy keeps proposing the unsafe action. For a world-model learner relabelling corrupts the dynamics data, so use the penalty or termination route instead. Keep executed actions for the model, encoder and reward head.
- **Distribution shift from the mixed behaviour policy.** TS2C Thm 3.2 (gap ∝ intervention rate β); JSRL §4.1 (guide data is out of distribution for the learner); RLIF §7.
- **Switching does not remove failures caused by the update itself.** SLowRL Table I: full fine-tuning plus a recovery trigger still had 7.5 / 27 failures, while restricting the update gave 0. WSRL App. F: freezing the policy only delays the dip.
- **For step-level over episode-level:** HACO ablation (dense, short takeovers teach better than long ones). Yang reports fallback use near 6.8% of steps, against design 18's whole probe episodes, which carried 40–55% of pre-handover fallen time.

## 5. Q4 — Adversarial assessment and one recommendation

**Arguments against step-level fallback**
1. **Novelty.** Yang 2022 and SOOPER already contain the mechanism, so a "new method" claim is thin. The paper would rest on showing it in a world-model planner under a dynamics shift, with fallen time as the cost.
2. **Walker.** The frozen agent falls as often as RAW's learner, and RAW's walker dip is a return dip. A fall-triggered fallback cannot beat RAW on walker fallen time by much. A value-triggered fallback would need the signal that already failed on walker (AUROC 0.82). The honest prediction is a tie on walker.
3. **Switching does not stop the dip** (SLowRL, WSRL). It only cuts how long the robot stays down during the dip.

**Arguments for it, given our diagnosis**
1. Design 18 lost mainly through probe episodes (3–6× the frozen agent's fallen time per episode, 40–55% of pre-handover fallen time). In step-level fallback the learner always acts (on-policy like RAW), and the frozen agent acts only while the robot is down. Probe cost disappears by construction.
2. On quadruped, RAW loses through long lying stretches, and the frozen agent gets up. Cutting lying stretches is exactly what a "fallen for k steps → frozen agent gets up → hand back" rule does. The trigger needs no critic, so the value-signal problem is avoided.
3. After handover the learner did not collapse on average (design 18), so the main risk is the early dip. A step-level rule turns itself off as falls stop (Yang: fallback use fell from 20% to about 0%).

**Recommendation: fall-triggered get-up handover**
- Who acts: the learner (full fine-tuning, as RAW) always acts.
- Trigger: when the observable fall state, the same definition as the fallen-time metric, has held for k consecutive steps, the frozen pretrained planner takes over.
- Hand-back: after the robot has been upright for m consecutive steps, with m > k as hysteresis (ThriftyDAgger §4.3), or after a cap. Do not use a world-model rollout check, because the learner's model is the exploited one.
- Learning signal: every executed transition (frozen ones included) trains the world model, encoder and reward head. For the learner's Q/policy targets, the step that triggers the takeover is marked terminal, with a fixed penalty or the frozen agent's value as the terminal value (SAILR / SOOPER). The fallback must not be free (EGPO).
- Must report: learner-alone evaluation every 10k steps; number of switches and fraction of steps under fallback; motion quality (smoothness, effort) in windows around switches (Yang §VI-B); fallen time against RAW.
- Must state in advance: walker is expected to tie. If a walker gain is required, the literature's lever is restricting the update (SLowRL, a low-rank or partial update), not a switching rule. That is a separate design, not part of this one.
- Implementation risks to check before registering:
  - TD-MPC2's MPPI warm-start (the shifted previous plan) must be kept or reset separately for each planner at a switch.
  - The DMControl tasks run without termination by default, so the terminal-at-switch target needs the codebase's episodic/termination path behind an option. The default behaviour must not change (CLAUDE.md rule).
  - A frozen-agent takeover in a mid-fall state that its sim training never saw may fail. Its get-up rate in the shifted dynamics is known for quadruped (it gets up) but should be counted.

## 6. Paper list with read depth

| Paper | arXiv | Depth |
|---|---|---|
| PEX | 2302.00935 | body |
| JSRL | 2204.02372 | body |
| Recovery RL | 2010.15920 | body |
| Leave No Trace | 1711.06782 | body |
| Yang et al., Safe RL for Legged Locomotion | 2203.02638 | body |
| SOOPER | 2601.19612 | body |
| SAILR | 2106.09110 | body |
| TS2C | 2303.01728 | body |
| RLIF | 2311.12996 | body |
| ThriftyDAgger | 2109.08273 | body |
| FARL | 2601.07821 | body |
| SLowRL | 2603.17092 | body |
| WSRL | 2412.07762 | body |
| EGPO | 2110.06831 | partial |
| HACO | 2202.10341 | partial |
| PVP | 2502.03369 | partial |
| SafeDAgger | 1605.06450 | partial |
| EnsembleDAgger | 1807.08364 | partial |
| Neural Simplex Architecture | 1908.00528 | partial |
| Smith et al. | 2110.05457 | partial |
| SQRL | 2010.14603 | partial |
| Sim-to-Lab-to-Real | 2201.08355 | abstract |
| Dynamic MPS | 2405.13863 | abstract |
| Shielding | 1708.08611 | abstract |
| Josifovski et al. | 2503.10949 | abstract |
| SEVI | 2610.31829 | abstract |
| FOSP | 2407.04942 | abstract |
| Policy Decorator | 2412.13630 | abstract |

Not found or not opened: HG-DAgger, Cal-QL body, "The Three Regimes of O2O RL" 2510.01460 body, and control-journal Simplex variants.
