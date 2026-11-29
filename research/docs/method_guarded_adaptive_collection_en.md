# Method: Guarded Adaptive Collection with Consensus Deployment

Draft of the method section (2026-11-29). Experimental claims are deliberately absent: the method is under test in design 20 (`research/docs/design20_guarded_adaptive_collection_ko.md`). Numbers quoted under *Design rationale* come from earlier designs; each is tagged with its design number and marked when it was not a registered comparison. Citations are given as arXiv identifiers and must be checked against the published record before submission.

---

## 1. Problem setting

We consider a source MDP $\mathcal{M}_s$ (the simulator) and a target MDP $\mathcal{M}_t$ (the real system) that share observation space $\mathcal{O}$, action space $\mathcal{A}$, reward function $r$ and discount $\gamma$, and differ only in their transition dynamics. The kind of difference is unknown to the agent. It may be a change of a simulator parameter (friction, actuator gain), or a change the simulator cannot express (a disabled actuator, an actuation delay).

An agent is pretrained in $\mathcal{M}_s$ with TD-MPC2 [Hansen et al. 2024, 2310.16828]. It consists of five parts:

- an encoder $h:\mathcal{O}\to\mathcal{Z}$;
- latent dynamics $d_s:\mathcal{Z}\times\mathcal{A}\to\mathcal{Z}$;
- a reward head $R$;
- an ensemble of action values $\{Q_i\}$;
- a policy prior $\pi$.

The pretrained controller plans with model predictive path integral control (MPPI) over horizon $H$. A candidate action sequence $\mathbf{a}=a_{0:H-1}$ from latent state $z_0=h(o)$ is scored as

$$
J(\mathbf{a};z_0,d)=\sum_{t=0}^{H-1}\gamma^t R(z_t,a_t)+\gamma^H\,\bar Q\big(z_H,\pi(z_H)\big),\qquad z_{t+1}=d(z_t,a_t),
$$

where $\bar Q$ is the average of two ensemble members drawn at random, as in the official planner. We write $\Pi[d]$ for MPPI with score $J(\cdot;\cdot,d)$, and $\Pi_0=\Pi[d_s]$ for the unadapted controller. A frozen copy of $\Pi_0$ is kept throughout.

The agent may collect a budget of $N$ episodes in $\mathcal{M}_t$ ($N=10$ in our experiments). After collection it deploys one controller. We ask for three properties of the deployed controller $\Pi^\star$:

1. **Gain:** $\eta_t(\Pi^\star)>\eta_t(\Pi_0)$ in conditions the simulator cannot express.
2. **No harm:** no evidence that $\eta_t(\Pi^\star)<\eta_t(\Pi_0)$, and no increase in falls, in any condition.
3. **Retention:** $\eta_s(\Pi^\star)\ge 0.9\,\eta_s(\Pi_0)$.

Here $\eta$ is the expected return in the indicated MDP. In addition we require a fourth, **collection-time** property. The robot must not spend more time fallen while gathering the $N$ episodes than it would under $\Pi_0$. On hardware, damage and human resets scale with this time.

## 2. Overview

The method changes only the latent dynamics, and it does so with data collected where the adapted model is wrong. It has three components, each responsible for one requirement.

- **(A) Dynamics adaptation.** A re-fit of $d$ on target data, regularised by source data. Only $d$ is trained. $h$, $R$, $\{Q_i\}$ and $\pi$ stay frozen.
- **(B) Guarded adaptive collection** *(gain, collection-time safety)*. Part of the budget is collected by the planner that uses the current adapted model. The frozen controller $\Pi_0$ takes over whenever the robot has been fallen for $k$ consecutive steps, and hands control back after $m$ consecutive upright steps.
- **(C) Consensus deployment** *(no harm, retention)*. The deployed planner ranks candidates by the smaller of their centred scores under the source and the adapted model.

## 3. Components

### 3.1 Dynamics adaptation

Given target data $\mathcal{D}$ (episodes of observations and actions) and a fixed set $\mathcal{D}_{\text{sim}}$ of nominal source episodes, we fit

$$
\mathcal{L}(d)=\tfrac12\,\mathcal{L}_{\text{cons}}(d;\mathcal{D})+\tfrac12\,\mathcal{L}_{\text{cons}}(d;\mathcal{D}_{\text{sim}}),
\qquad
\mathcal{L}_{\text{cons}}(d;\mathcal{D})=\mathbb{E}_{\mathcal{D}}\Big[\tfrac1H\sum_{j=1}^{H}\rho^{\,j-1}\big\|\hat z_{t+j}-\operatorname{sg}\,h(o_{t+j})\big\|_2^2\Big],
$$

with $\hat z_t=h(o_t)$, $\hat z_{t+j}=d(\hat z_{t+j-1},a_{t+j-1})$, stop-gradient $\operatorname{sg}$, and the official temporal weight $\rho$. This is TD-MPC2's own latent consistency loss restricted to the dynamics network.

Every fit starts from $d_s$ rather than from the previous round's model. A fixed number of gradient steps $U$ is used. Half of each minibatch comes from the source data, which anchors $d$ near $d_s$ on states the target data does not cover. We denote the result $\operatorname{fit}(\mathcal{D})$.

### 3.2 Guarded adaptive collection

**Collector.** After the first round, data are collected by $\Pi[d_r]$, the ordinary planner with the current adapted model, with the exploration noise used during training. Neither a penalty nor a consensus is applied.

This planner is not designed to seek model error. It acts on the adapted model's predictions, so it reaches the states where those predictions are wrong and where the planner relies on them. Its data therefore correct the model exactly on the state distribution the adapted model induces. This is the data-aggregation principle of Ross & Bagnell [1203.1007] in its two-round form.

**Guard.** Let $\phi(s)\in\{0,1\}$ indicate a fallen robot.
- In simulation, $\phi$ thresholds the torso height (walker) or the vertical component of the torso's up axis (quadruped).
- On a legged robot, the same quantity is the gravity direction measured by the IMU.

Control alternates between the collector $\Pi[d_r]$ and the frozen $\Pi_0$ by a counter rule with hysteresis:

$$
\text{collector}\to\Pi_0 \ \text{ if } \sum_{\tau=t-k+1}^{t}\phi(s_\tau)=k,
\qquad
\Pi_0\to\text{collector} \ \text{ if } \sum_{\tau=t-m+1}^{t}\big(1-\phi(s_\tau)\big)=m,\quad m=2k .
$$

At every switch the incoming planner discards its warm start. Every executed transition is added to $\mathcal{D}$, whichever controller acted.

Because only the dynamics are trained, the takeover cannot corrupt a value estimate. A learner that trains its value through takeovers learns that failure is cheap [EGPO, 2110.06831]. Such methods therefore mark the takeover as terminal or penalise it [RLIF, 2311.12996; SAILR, 2106.09110]. Here transitions are physical, whoever chose the action, and no such treatment is needed. The frozen controller's get-up segments also add target data in fallen and tilted postures. That is where the adapted model is least accurate.

**Choice of $k$.** The rule is fixed before any run of the method. It is evaluated on data from the source controller and from earlier fine-tuning checkpoints:

- **C3 (the guard works):** among takeovers, the fraction that reach handback within $50+m$ steps is at least $0.8$.
- **C1 (normal falls are left alone):** at most $20\%$ of the falls of the frozen controller and of recovered checkpoints last longer than $k$ steps.
- **C2 (long lying is caught):** at least half of the fallen time of collapsed checkpoints lies beyond the first $k$ steps of each fall.

The rule takes the smallest $k\in\{3,5,10,15,20,30\}$ that meets C3. Among those it prefers $k$ that also meet C1 and C2. If no $k$ meets C3, the guard is declared ineffective for that condition.

### 3.3 Consensus deployment

For a candidate set $\mathcal{C}$ in one MPPI iteration, let $J_s(\mathbf{a})=J(\mathbf{a};z_0,d_s)$ and $J_r(\mathbf{a})=J(\mathbf{a};z_0,d_r)$. Each score is centred over the candidates:

$$
A_x(\mathbf{a})=J_x(\mathbf{a})-\frac{1}{|\mathcal{C}|}\sum_{\mathbf{a}'\in\mathcal{C}}J_x(\mathbf{a}'),\qquad x\in\{s,r\}.
$$

Candidates are ranked by

$$
S(\mathbf{a})=\min\big(A_s(\mathbf{a}),A_r(\mathbf{a})\big)=\tfrac12\big(A_s+A_r\big)-\tfrac12\big|A_s-A_r\big| ,
$$

which replaces $J$ in MPPI's elite selection and weighting. All other planner settings are unchanged.

A candidate scores well only if both the source model (with its consistent value) and the adapted model rate it above their own average. Two failure modes are excluded this way:

- the adapted model's optimism in regions its data do not cover;
- the source model's error in the changed dynamics.

The second form shows the rule as mean minus a disagreement penalty with coefficient $\tfrac12$. The rule has no tuned parameter.

## 4. Algorithm

```
Input : frozen pretrained agent (h, d_s, R, {Q_i}, π); nominal source episodes D_sim;
        budget split E_1 + E_2 = N; guard parameters (k, m = 2k)
1  D   ← collect E_1 episodes in M_t with Π_0                           (exploration noise on)
2  d_1 ← fit(D)                                                          (§3.1, from d_s)
3  D   ← D ∪ collect E_2 episodes in M_t with Π[d_1], guarded by Π_0     (§3.2, exploration noise on)
4  d_2 ← fit(D)                                                          (§3.1, from d_s)
5  deploy consensus(d_s, d_2)                                            (§3.3, no exploration noise)
```

Steps 3–4 can be repeated with smaller rounds. Whether more rounds help at a fixed budget is an open question (§7).

## 5. Implementation details

| Item | Value |
|---|---|
| Pretrained agent | Public TD-MPC2 single-task checkpoint, model size 5 M parameters |
| Planner | MPPI, horizon $H=3$, 512 samples of which 24 from $\pi$, 6 iterations, 64 elites, temperature 0.5 |
| Budget | $N=10$ episodes of 500 control steps, split $E_1=E_2=5$ |
| Dynamics fit | $U=2{,}000$ Adam steps at the official learning rate and gradient clipping; half of each batch from 20 nominal source episodes |
| Guard | $k=3$, $m=6$ (from the rule in §3.2); fall indicator as in §3.2 |
| Deployment | Consensus planner of §3.3, no exploration noise |
| Trainable parameters in the target domain | Latent dynamics only |

The official TD-MPC2 code is used unmodified. The guard, the consensus score and the fitting loop wrap it from outside.

## 6. Design rationale

*Preliminary evidence from our earlier experiments. These comparisons motivate the design. The registered test is design 20.*

- **The bottleneck is model accuracy, not the value.**
  - Exact dynamics over the planning horizon, with the unchanged source value, beat $\Pi_0$ by large margins in 8 of 10 changed conditions.
  - The exceptions: one condition is indistinguishable ($+15$, $[-53,+72]$). The other loses at $H=3$ but not at $H=10$ or $H=25$.
  - Re-fitting the terminal value to observed returns was exploited by the planner: planned value 99 against realised 1.9 (design 05).
  - This is why only $d$ is adapted.
- **Data from the adapted planner close the model gap.**
  - Unregistered comparison (design 07): when the second half of the budget was collected by $\Pi[d_1]$ instead of $\Pi_0$, deployed return rose by $+32.9$ $[+11.3,+54.5]$ and $+68.8$ $[+51.6,+86.0]$ in two conditions.
  - Two such episodes already reduced the model error on the adapted planner's states to $0.63$ and $0.39$ of the first-round model's, against $0.92$ and $0.80$ for the control (design 08).
- **That collection is costly.**
  - Fallen time during collection rose from $0.13$ to $0.36$ in one condition.
  - Collection return fell from $416$ to $100$ in another, without any fall.
  - The guard addresses the first kind of cost. The second is addressed by limiting the number of adaptively collected episodes (§7).
- **The frozen controller can stand the robot up.**
  - It got up from the fallen states of collapsed fine-tuning checkpoints in $94\%$ and $100\%$ of takeovers at $k=3$ (design 19).
  - It gets up 2.5–10 times faster than a collapsed learner (16 vs 167 and 7.6 vs 33 steps per fall).
- **Consensus deployment is safe and retains the source behaviour.**
  - It passed a no-harm test (lower 95% bound above $-25$) in 10 of 10 changed conditions (designs 10, 16).
  - Its nominal-domain return is $1.00$–$1.01$ times that of $\Pi_0$ (design 06).
- **An observable trigger instead of a learned risk estimate.**
  - Critics and risk estimates trained in simulation are miscalibrated under changed dynamics [SLowRL 2603.17092, §VII; Yang et al. 2203.02638, §VI-B].
  - In our data, the best learned signal separated collapse from recovery with AUROC $0.82$ in one condition (design 17).
  - A fall is directly measurable on hardware.

## 7. Scope, open choices and limitations

- **What is new.** Each component exists in prior work:
  - aggregation of data from the model's own planner [Ross & Bagnell 1203.1007; SimDist 2603.15759];
  - handover to a conservative prior while keeping the transitions [SOOPER 2601.19612; Yang et al. 2203.02638];
  - autonomous recovery from falls during real-world fine-tuning [Smith et al. 2110.05457];
  - ensemble-style conservative deployment.

  The contribution is the combination for few-shot world-model adaptation, a controlled same-budget comparison that also reports the cost of collection, and the mechanism (model error in fallen postures). We do not claim a new algorithm or a performance guarantee.
- **Open choices**, to be settled by experiment:
  - who guards ($\Pi_0$ or the consensus planner) when $\Pi_0$ itself falls often in the target condition;
  - whether to take over before a fall rather than after;
  - how to limit exposure when the cost is lost return rather than falls;
  - the number of rounds at a fixed budget.
- **Limitations.**
  - The fall indicator uses privileged simulator state. On hardware it maps to the IMU only for posture-based definitions.
  - The method narrows the gap between learned and exact dynamics. It does not approach what full fine-tuning reaches with large data.
  - In conditions the latent state cannot represent (e.g., an actuation delay without action history), the exact-dynamics reference is unreachable in principle.
  - All results use one pretrained checkpoint, $N=10$ and $H=3$.
