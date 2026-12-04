# Cold review, RSS 2027 Stage 1

**Submission:** "Identify, Retrain, Guard: Adapting Simulation-Pretrained World Models to Large Actuator Changes" (anonymous, 6 pages: 5 content + 1 references)

**Basis of this review:** the PDF only (all six pages, figures and tables), with the LaTeX source and the three figure sources consulted for plotted values that cannot be read off the PDF. Nothing else was read. Reference checks are from memory only; I did not look anything up.

---

## 1. Summary of the claim

The paper claims that, when a legged robot's actuators differ strongly from simulation, fine-tuning only the latent dynamics of a simulation-pretrained world model on a few minutes of real data (the Simulation Distillation recipe) does not restore control and can make it worse. It hypothesizes that the same data are better used to fit a low-dimensional actuator model (delay, servo stiffness, torque limit) through the frozen pretrained model, to retrain model, value and policy in the simulator with that fit, and to let the frozen model guard deployment (admission test, online gate, fallback to a two-model "consensus" planner). Evidence is simulation only, mostly on three DMControl tasks with TD-MPC2 at horizon 3; Stage 2 promises a Go1 hardware demonstration with a software-injected torque limit and delay, plus five supporting tests.

---

## 2. Scores

### Value of Hypothesis: 2 / 4

The hypothesis is falsifiable, and the paper is unusually explicit about how it could fail (Table III has a "Rejected if" column). That is the best part of the submission. It scores 2 and not 3 for three reasons.

1. **Confirmation would be close to expected.** Every shift tested lies exactly inside one of the three hand-written actuator families (the stiffness model is the stiffness scaling; the torque-limit model is the clip; the delay model is the delay). That fitting a dozen parameters of the true family from 5,000 transitions beats fitting a latent dynamics network on the same data is not a surprising claim. The paper's own Related Work says the neighbouring result is already published: "NFC [25] reports a policy fine-tuned in a calibrated simulator beating TD-MPC2 fine-tuned on real data", and "SPI-Active [19] identifies inertia and a torque-saturation scale of a quadruped by rollout matching and beats wide randomization on hardware".
2. **The part that is new has no evidence of being needed.** What separates IRG from identify-then-retrain is (a) identifying through the frozen world model instead of simulator rollouts and (b) the guard. For (a) there is no comparison at all with rollout matching, and Stage 2 asks only for non-inferiority ("not worse than rollout-matching identification", margin -25). For (b) the paper says itself: "Without the admission test, return is unchanged for mass ... and higher for friction ..., so its need is not shown" (Limit iv), and "IRG without gate" is equal or higher on target return in all four panels of Fig. 3.
3. **The hardware shifts are software-injected and in-family.** "Both are injected in software." The real gap (T6) is labelled "relevance; not implied by the hypothesis". A confirmed hypothesis therefore shows that a robot recovers from a perturbation the authors wrote, with a model that has the form of that perturbation.

*Single change that would raise it to 3:* make the hypothesis about the part that is new and that a robot needs: either (i) a head-to-head with rollout-matching identification plus the same retraining in which the guard prevents a harm that the unguarded pipeline shows, or (ii) a physical, non-injected actuator fault as the hardware condition. Without new experiments, the hypothesis can at least be restated as a robot capability with a threshold ("a Go1 limited to x% torque, which falls N times per minute with the unadapted and the fine-tuned planner, walks with at most M falls after five minutes of data and one retraining") and T3 turned from non-inferiority into a test with a stated advantage.

### Feasibility of Conclusion: 3 / 4 (low 3)

A conclusion on the simulation tests is very likely: the criteria are fixed, the DMControl machinery evidently runs at 16 seeds per arm, and a rejection is also a conclusion. The hardware conclusion is much less certain, and I would put its chance of arriving complete and on time below one half:

- "On the physical Go1, the unmodified SimDist planner and its dynamics fine-tuning have run ...; no component of this paper has."
- IRG has never been run in the hardware's model family, not even in simulation: "Go1-simulator port during the Stage 1 review". The only Go1-simulator results are for the baseline and for a privileged exact-dynamics reference.
- The only torque-limit result for IRG is +24 on a DMControl quadruped at horizon 3, after the first registered model failed (0 of 16 admitted).
- Hardware retraining "means rerunning the SimDist pipeline in the identified simulator (expert policy, six hours in an earlier run, then data generation and world-model training)", three to six times, inside a four-week hardware window that overlaps with T2-T5.
- "consensus doubles the rollouts per step, so 50 Hz is checked first": the fallback itself is not yet known to run in real time.
- 15 trials per arm, a 97.5% interval and a sign requirement in each of three adaptations is a strict criterion with unknown power (the power check is planned for week 1).

A second reviewer could defensibly give 2 here. I give 3 because the plan has a go/no-go test before hardware (T2), a fallback condition ("hardware then uses reduced PD gains"), a spare week, and counted robot runs (about 225).

*Single change that would raise it to 4:* one end-to-end IRG run in the Go1 simulator at the torque limit planned for hardware (fit admitted or not, return against consensus, wall-clock of the retraining, control rate with consensus), even on two or three seeds. Without new experiments: cut the plan to T1-T3, declare T4-T6 optional, and state the week-1 go/no-go rule and what is reported if it fails.

---

## 3. Strengths

- Hypothesis, requirements (no harm, retention, gain) and rejection criteria are stated before the results; pre-registered results are marked.
- Seed-level intervals over 16 seeds in the main figure, with per-seed dots (Fig. 3).
- Negative controls that matter: retraining with nominal or random actuator parameters ends below the baseline, so the gain comes from the identified parameters.
- Candid limits: privileged identification is better, weak shifts are not admitted, the admission test is not shown to be needed, families are not told apart, a data-free randomized agent matches IRG for weakened actuators.
- The leg-off result is large and clean: 504 to 736 return over consensus fine-tuning (+232 [206, 259]), 16 of 16 seeds above every baseline seed.
- The "exact dynamics with frozen value" reference is a useful measurement device, and the observation that it is beaten by retraining (Table II) is interesting.

---

## 4. Weaknesses, most serious first

**W1. The preliminary evidence and the hardware demonstration do not meet.** The strong results are a disabled leg and a delay, on DMControl tasks, with TD-MPC2, at horizon 3. The hardware demonstration is a torque limit and a delay, on a Go1, with a SimDist model, at horizon 25. For the torque limit, the only IRG result is "gains a small 24 over consensus" (zero-shot 582, consensus 583, IRG 607): a 4% change, smaller than the 25 units the paper itself defines as the margin below which a difference does not count as harm. In the Go1 family IRG has not been run. The paper says so in pieces ("another model family than TD-MPC2", "no component of this paper has") but never in one place, and the abstract's "Stage 2 demonstrates IRG on a physical Go1 with torque-limited motors" reads as the natural continuation of results it is not.

**W2. The paper's own Go1 evidence questions the Retrain stage for the hardware.** In the Go1 simulator, "with exact dynamics there are no falls (43)" with the frozen value. The argument for retraining ("value and policy matter", Table II) is made at H = 3, and the Limitations say "in cheetah-friction the harm of the stale value vanished at H = 10 and 25, so it may matter less at the horizon of the Go1 model". If correct dynamics with the frozen value already remove the falls at horizon 25, the natural hardware method is the torque-limit rewrite in front of the frozen model (the "latent shortcut", minutes), not a retraining of hours. The paper does not discuss why retraining is planned for the torque limit on the Go1.

**W3. The nearest existing approach is not tested, and the paper reports that it works.** Rollout-matching identification plus retraining is only cited in the results sections, yet the plan section says: "In earlier Go1-simulator runs, rollout matching on walking logs identified a torque-limit scale of 0.4 as 0.45-0.50, and retraining the policy prior around it cut falls from 4.1 to 0.4 per 1000 steps." That is an existing approach succeeding on the hardware's shift in the hardware's simulator, where IRG has no result. The paper's stated advantage, "identification needs no motion capture, state resets or designed excitation", is not shown, and it is unclear how it differs from the cited [5], described as using "onboard sensing only". Retraining needs the simulator anyway, so what identifying through the latent model saves is not stated.

**W4. The "existing approach fails" evidence is thinner than the abstract says.** See 5(a). In short: the baseline is the authors' variant of the SimDist recipe with about one sixth of SimDist's data and a changed batch composition; the Go1 claim uses falls (18 vs 20, six robots, no interval) while reward per step in the same sentence rises from 7 to 18; the contact-versus-actuator story is contradicted by Fig. 2; and "significantly worse" in four conditions cannot be checked because the fine-tuning markers have no intervals.

**W5. The second half of the hypothesis (the guard) has almost no positive evidence.** "The same frozen model can guard the result so that a wrong identification does no harm." What is shown: the gate restores source-domain return (0.80 to 1.00 etc.) by switching back to the fallback when the shift is absent, and friction/mass/no-shift fits are not admitted. What is not shown: any case where a wrong fit would have harmed and the guard stopped it. Limit (iv) says the admission test's need is not shown; Limit (v) says a wrong actuator family is admitted; Limit (iii) says mixed shifts are admitted with a biased fit (0.13-0.53 for a true 0.35) and "their return is not measured yet". A real robot with an injected torque limit is a mixed shift (injected limit plus real gap), so the hardware test sits in the unmeasured case. Source retention is also in tension with "The shift is assumed fixed after adaptation".

**W6. Post-hoc elements in the method, disclosed but accumulating.** The retraining check "was added after the experiment of Fig. 3, where it would have caught the one collapsed agent". The torque-limit model is the second attempt, "chosen on calibration data after that failure". The admission threshold 0.65 was "fixed on earlier seeds". Each is honest; together they mean the method as described has not been run once as a whole in its final form.

**W7. Where the comparison is fair, the advantage is narrow.** A randomized continuation of the pretrained agent with no target data is "not separable from it for weakened actuators (+27 [-5, +59]; +7)". From Fig. 3 that data-free agent (573) is also above the consensus baseline (542). So for one of the two stiffness conditions, the real data and the identification are not shown to matter. Only the leg-off condition separates IRG from everything.

**W8. "Large" is never quantified, and "safe" does not mean safe.** No unshifted return is given for any task, so a reader cannot tell how much each shift costs (zero-shot under the torque limit is 582, higher than under leg-off or weak actuators; is that a large change?). "Safe means (i) and (ii), not the absence of falls": the "safe base" still falls 5.3, 2.8 and 11.3 times per episode, and IRG 2.9, 1.1 and 3.9. A fall is not defined. For a robotics audience, "safe dynamics fine-tuning", "consensus is safe" and "guard" will be read as physical safety.

**W9. Time to recovery is hidden.** "walk well again after a few minutes of real data" omits that retraining "takes hours" in DMControl and at least six hours plus data generation and world-model training on the Go1 pipeline. The baseline costs 2,000 gradient updates.

**W10. Density.** Six tests, six numbered limits, three confidence conventions (95%, 97.5%, "no interval"), seed counts of 2, 3, 4, 6, 8, 16 and 32, and about a dozen coined terms (standard adapted model, consensus, safe base, exact dynamics, headroom, latent shortcut, command rewrite, action-channel model, counterfactual data, admission, gate). "Action-channel model" (Table I) and "true-shift counterfactual data" are not defined in the text.

---

## 5. Direct answers

### (a) Does the paper convincingly show that existing approaches fail under a large actuator gap?

**Partly, for one approach, and less than the abstract states.**

Tested:

| Approach | Where | What the paper shows | Fair version? |
|---|---|---|---|
| Dynamics-only fine-tuning (SimDist recipe) | TD-MPC2, ten DMControl shifts, 16 seeds | Worse than zero-shot in 4 of 10; better in 6 of 10, some by a lot (+286, +198) | Authors' variant: 5,000 transitions (about 4 minutes; SimDist used "about half an hour"), 2,000 updates, "unlike SimDist, draw half of each batch from simulation data", horizon 3. Whether learning rate or update count were tuned is not stated. 5x updates is checked on three conditions |
| Same, SimDist model itself | Go1 simulator, torque limit x0.4, six robots | Falls 18 (unadapted) vs 20 (fine-tuned); reward per step 7 vs 18 x10^-3; exact dynamics 43 | 45,000 transitions (15 minutes), half of SimDist's budget. No interval on falls; denominator of "18 times" not given. Reward more than doubles, which the abstract does not say |
| Uncertainty penalty (FOWM-style) | DMControl, three coefficients | Each fails no-harm in at least one of six conditions | Only coefficient 1 is plotted, without intervals; which six conditions is unclear |
| Fine-tuning everything online | Quadruped, actuators x0.35, three seeds | Reaches 667 after 200 episodes, dips to 157-298, keeps 0.59 of source return | Three seeds, one condition, no interval |
| Randomized continuation of the pretrained agent | Quadruped, two conditions | Far below IRG for leg off; not separable for weak actuators | A continuation, not randomization from scratch (deferred to T3) |

Only cited, not tested: online adaptation (RMA), policies trained with emulated degradation [10], rollout-matching identification (SimOpt, SPI-Active, [5]), delta-action or residual simulator correction (ASAP), latent-residual world-model adaptation (ReDRAW), NFC. The nearest prior art, rollout matching, is in this group, and the paper's one mention of running it reports success (W3).

Specific problems with the failure claim:

- **Abstract: "the fine-tuned planner falls as often as the unadapted one".** True for falls (18 vs 20) but in the same sentence reward per step goes from 7 to 18, about 30% of the way to the exact-dynamics value of 43. Choosing falls for the abstract and leaving reward in a parenthesis is selective.
- **"contact changes are within its reach, actuator limits are not".** Fig. 2 says otherwise for DMControl: the largest harm of fine-tuning is cheetah friction (-312), a contact change, and fine-tuning helps in two of the five actuator conditions (cheetah one leg +37, cheetah delay +19). Harm in 3 of 5 actuator conditions and 1 of 5 mass/friction conditions is suggestive, not a dichotomy. The paper itself attributes the cheetah-friction harm to the stale value at H = 3.
- **"Prediction error decreases while control degrades".** The prediction error is "measured without the simulation half, one seed each", i.e. on a different training configuration than the one whose control is plotted, with one seed.
- **"significantly worse" in four of ten.** The open markers in Fig. 2 have no intervals; walker delay is at -25, exactly the no-harm margin.
- **Hardware.** The hardware arms are zero-shot, consensus and IRG. Plain dynamics fine-tuning, rollout matching and randomization are not hardware arms, so Stage 2 will not show on the robot that an existing approach fails. The abstract's "tests it against rollout-matching identification and domain randomization" can be read as hardware baselines; Table III puts them in DMControl (T3).

A fair summary the evidence supports: "a short-data variant of dynamics-only fine-tuning is unreliable at horizon 3 (harmful in 4 of 10 shifts), and in a Go1 simulator it does not remove falls under a torque limit although it raises reward". That is weaker than "existing approaches fail when the actuator gap is large".

### (b) Does the paper convincingly show that the method lets the robot do well under a large gap?

**For a simulated DMControl quadruped with a disabled leg and a simulated walker with a delay, yes. For the robot and shift of the hardware demonstration, no.**

Strong:
- Quadruped, one leg off: IRG 736 vs consensus fine-tuning 504, +232 [206, 259], 16 seeds with no overlap; +368 over the data-free randomized agent; nominal and random retraining far below; falls 5.3 to 2.9 per episode.
- Walker, one-step delay: +255 [244, 265], falls 11.3 to 3.9, no retraining needed. This is the "latent shortcut", essentially an action-delay fit; the paper notes the model "has the form of [1]".

Weak or small:
- Quadruped, actuators x0.35: +58 [33, 83] over consensus, but not separable from a randomized agent that uses no target data (+27 [-5, +59]); one of 16 IRG seeds is below the baseline mean; without the gate one seed collapses to 146.
- Quadruped, torque limit x0.3: +24 [15, 34], second-attempt model, no randomized or random-parameter control row in that panel, falls not reported, and zero-shot is already 582.
- Privileged identification is better by +71 (actuators), and IRG keeps about two thirds of the gain available from the true stiffness (leg: 731 vs 841 against 515; actuators: 622 vs 667 against 516; Table II, unpaired, four and eight seeds, no intervals).
- Weaker shifts (x0.6, x0.8) are not admitted, so the method does nothing there; the hardware torque limit is planned "between x0.4 and x0.6".
- Absolute performance: the unshifted return is not given, so "do well" cannot be judged. After IRG the quadruped still falls 2.9 times per episode with a leg off.

Resting on another robot, model or shift than the hardware demonstration:
- All IRG results: TD-MPC2, DMControl, H = 3. Hardware: SimDist model, Go1, H = 25.
- The strongest result (leg off, a stiffness change) is not a hardware condition. The hardware retraining condition (torque limit) is the weakest result.
- The DMControl "torque limit" clips actuator force "at 0.3 of a nominal reference" on a position-servo benchmark model; the Go1 simulator result uses x0.4; the hardware level is not yet fixed. Three levels, three systems.
- DMControl retraining is 100k steps from a checkpoint; Go1 retraining is a different pipeline (expert policy, data generation, world-model training) that has not been run with an identified parameter from IRG.
- In every simulated test the shift is exactly in the model family. On hardware the injected shift sits on top of the real gap (the mixed case of Limit iii).

### (c) Is "what the robot can now do" clear on the first page?

**No. It is stated as a need, then buried.** The first sentence of the abstract states the need well ("need controllers that walk well again after a few minutes of real data and that do not put the working controller at risk"). The result sentence is relative, unit-free and hedged four times in one breath: "IRG raises return over safe dynamics fine-tuning under a disabled leg, weakened actuators and a delay, with about half the falls, and by a small margin under a torque limit, and keeps source-domain return; the same retraining with nominal or random actuator parameters gives no gain, and identification with privileged simulator state is still better." There is no number, the baseline has a name the reader does not yet know, and the abstract ends on a limitation and a future-tense promise. Page 1 has no figure; Fig. 1 (page 2) is a flow chart of the method, not of an outcome. The contributions paragraph ends with "The ingredients are not new".

What a reader remembers after two minutes: "Fine-tuning latent dynamics can hurt. They fit a few actuator parameters through the frozen model, retrain in simulation, and add a fallback. Simulation only; hardware is promised. Three stages, many caveats." The reader does not remember a robot doing something, a number, or which of leg/actuator/torque/delay is the headline. The reader also may not register that nothing has run on hardware until the contributions paragraph ("it is shown in simulation and is to be demonstrated").

### (d) Overclaims, inconsistencies, unclear figures and tables

Overclaims:
- "Go1 simulator. The same holds for the model family of our hardware" under the heading "Dynamics fine-tuning is not enough; consensus is safe". Consensus with a *learned* model was not run in the Go1 simulator (the plan says it goes to hardware "only after passing their tests in the Go1 simulator"); only consensus with privileged exact dynamics was.
- Abstract, "falls as often as the unadapted one" while reward more than doubles (see 5a).
- "contact changes are within its reach, actuator limits are not" (see 5a).
- "on ten TD-MPC2 benchmark shifts": the tasks are benchmark tasks; the shifts are the authors' own.
- "value and policy matter, and identification error costs return" rests on Table II: unpaired rows, 8, 4 and 3 seeds, a reference from "two episodes per seed", no intervals.
- Contribution (i), "a procedure that turns minutes of onboard data into a controller for strongly changed actuators": shown for one benchmark quadruped; hours of retraining omitted.
- Abstract, "Stage 2 demonstrates IRG on a physical Go1": present tense for an untested chain.

Inconsistencies:
- Torque-limit level: x0.3 (DMControl), x0.4 (Go1 simulator, where the unadapted planner "falls 18 times"), and hardware "between x0.4 and x0.6 ... where the unadapted planner still walks".
- The six "mass, friction and actuator conditions" in Sec. V-A: Fig. 2 has two mass, three friction and three non-delay actuator conditions (eight). Which six is unclear.
- Zero-shot and consensus values differ across Fig. 2, Fig. 3 and Table II for the same condition (leg off zero-shot 483 / 472 / 466; consensus gain over zero-shot +35 / +32 / +49; actuators +18 / +29 / +4). The caption note "Seed sets differ between figures and tables" explains it but the reader has to reconcile three baselines.
- Requirement margin "25 (5% of a typical return)" is 13-14% of zero-shot where zero-shot is 174-198 (cheetah one leg, walker delay).
- Retention is a requirement, yet "The shift is assumed fixed after adaptation".
- The always-on delay gain is +278 in Table I and +287 from Fig. 3 (different seeds; not stated next to the numbers).

Figures and tables:
- **Fig. 2.** Intervals only on consensus; the claim of the figure ("fine-tuning can harm") is about the markers without intervals. Rows are in no visible order. The x-axis has no stated scale (DMControl return out of 1000 is assumed, never said). The penalty arm is one of three coefficients. Caption says 16 seeds; the protocol says 10 target and 3 source episodes per seed here, against 20 and 5 elsewhere.
- **Fig. 3.** The four panels have different x-ranges (900, 600, 300, 450 units wide), so the +24 of the torque limit looks comparable to the +58 of weak actuators. The torque-limit panel has one control row and the delay panel none; the caption does not say which rows are absent or why. Row label "Randomized training, no data" versus text "randomized continuation of the pretrained agent". The four retention pairs in the caption are not tied to panels. The "gain" in the panel title is in small grey type although it is the result. Falls, in the abstract, are not in the figure.
- **Table I.** Sits a page after its discussion and is first cited for a Sec. V-C statement. The caption mixes 8, 16 and 32 seeds and "no interval". "Action-channel model" and "true-shift counterfactual data" are not defined; what makes the data "counterfactual" is unclear to me.
- **Table II.** No intervals, mixed seed counts, "rows are not paired", one cell from a "separate experiment, three seeds". The equal 667 in two rows of different provenance invites a comparison the caption forbids.
- **Table III.** Why 97.5% and not 95% is not explained (a correction for two comparisons? unclear). For T1 it is unclear whether both hardware conditions must pass. "Rejected if ... the torque-limit fit is not admitted" makes a method failure and a hypothesis failure the same event.
- **Go1 paragraph.** "falls 18 times" (per what?), "reward per step 7 and 18 x10^-3", "(43)", "(39; +32 [+26, +38] over unadapted)": units and denominators have to be guessed.
- Falls are never defined for walker or quadruped; "falls per episode drop from 5.3 to 2.9" does not say from which arm (zero-shot or consensus).
- Three interval conventions in one paper (95%, 97.5%, none) with the rule given only in the Protocol paragraph.

---

## 6. Changes

### Five changes possible in one day without new experiments, in order of value

1. **Rewrite the abstract and the first column around one outcome with numbers already in the paper, and say plainly what is simulated.** For example: with one leg disabled, ten episodes of data take the simulated quadruped from 472 (unadapted) and 504 (fine-tuning with fallback) to 736 return and from 5.3 to 2.9 falls per episode; retraining with wrong parameters gives 270-360. Then one sentence of scope (three hand-written actuator families; strong shifts; hours of retraining), one sentence on hardware status (base planner has walked; IRG has not run on the robot or in its simulator). Move "privileged identification is still better" and the torque-limit hedge out of the abstract. Add the unshifted return per task (already measured, since retention is computed from it) so that "large" has a number.

2. **State the baseline claim exactly as tested and remove the three overstatements.** Say: dynamics-only fine-tuning in the authors' short-data setting (5,000 transitions, half-simulation batches, H = 3) is harmful in 4 of 10 shifts and helpful in 6. For the Go1 simulator give falls and reward together (18 vs 20 falls; 7, 18, 43 reward) with the denominator. Drop or qualify "contact changes are within its reach, actuator limits are not" and "The same holds for the model family of our hardware". Add a five-row table "approach / tested or cited / where / outcome" (the table in 5a can be built from the paper's own numbers) so that the reader sees at once that rollout matching and randomization from scratch are Stage 2 baselines.

3. **Add a small "what is shown where" table and put W1 in one sentence.** Rows: leg off, actuators x0.35, torque limit, delay. Columns: DMControl/TD-MPC2/H=3 (IRG gain with interval), Go1 simulator/SimDist/H=25 (baseline only), hardware (planned arm). Say explicitly that the hardware retraining condition is the one with the smallest preliminary gain, and why it was chosen over the stiffness condition (or change the plan: T2 already contains "on one leg", and the Table III fallback is "reduced PD gains", which is the family with the strong result). Address W2 in one sentence: why retraining rather than the latent shortcut at horizon 25.

4. **Split and re-scope the hypothesis; rename "safe".** H1: identify plus retrain beats dynamics fine-tuning when the shift lies in a modelled actuator family. H2: the guard makes a wrong or partial identification harmless. Say that H1 has preliminary support for stiffness and delay and H2 has support only for absent shifts (retention), with Limits iii-v open. State what identifying through the frozen model buys over rollout matching, or state that this is untested. Replace "safe" by "no-harm" or "non-inferior" throughout, define a fall, and say which arm "from 5.3" refers to.

5. **Figure and table hygiene.** Fig. 2: add intervals or a significance mark to the fine-tuning markers, sort rows, name the return scale. Fig. 3: note the absent control rows per panel, make the gain line prominent, either share the x-scale or print the axis width, tie the retention pairs to panels. Table II: add intervals where seeds allow or move it to text. One interval convention, stated once. One name each for the delay model / action-channel model / latent shortcut / command rewrite. Move Table I next to Sec. V-B. Mark T1-T2 as core and T4-T6 as optional in Table III, with the week-1 go/no-go rule. Fill the Paper-ID.

### Experiments that would matter most, if there were time

1. IRG end to end in the Go1 simulator at the hardware's torque limit (this is T2; even two or three seeds before submission would change the feasibility judgement), including wall-clock of the retraining and the control rate with consensus.
2. The torque-limit rewrite in front of the frozen SimDist model without retraining, at horizon 25 (does Retrain matter at the hardware's horizon?).
3. Rollout-matching identification with the same retraining and the same guard, head to head in the DMControl quadruped, including one case where the unguarded pipeline harms.
4. Return under mixed shifts (Limit iii), since the hardware condition is one.
5. The baseline at SimDist's own data budget (about 30 minutes) under the actuator shifts, so that its failure cannot be put down to five minutes of data.
6. Domain randomization from scratch over the stiffness and torque-limit families.
7. One physical, non-injected actuator change on the robot (payload near the torque limit, a mechanically restricted or thermally limited leg), which is what the title promises.
8. More than one checkpoint per task; a second quadruped task.

---

## 7. Desk-rejection risks

- **Paper-ID placeholder.** The author line reads "Author Names Omitted for Anonymous Review. Paper-ID [add your ID here]". Fill it.
- **Page limit.** Six pages: content ends at the bottom of page 5, references alone on page 6. This complies with "5 + 1" as described, with no slack at all; any added line pushes content onto page 6.
- **Page numbers.** The PDF has none (IEEEtran conference default). Whether the RSS 2027 instructions ask for them I do not know; check.
- **Anonymity.** No names, affiliations, acknowledgements or links in the text. PDF metadata has empty Title and Author. The creation date carries a "KST" time-zone tag, a weak geographic hint that can be stripped. The sentences about "earlier Go1-simulator runs" and the robot having run "about 30 minutes of walking" describe unpublished own work without identifying it, which is acceptable. The "timestamped document" of pre-registration must not be linked if it is in an attributable repository.
- **References.** Nine of 25 entries are dated 2026 ([1], [3], [5], [10], [14], [15], [17], [18], [23]); I could not verify these and did not look them up. Reviewers will check them, so each should be confirmed against the source, in particular the venues given as "ICML 2026" for [3] and "RSS 2026" for [15], and the arXiv numbers 2610.38657 and 2611.28350, which are high but not impossible. The older entries I can judge from memory look right ([2], [4], [6], [7], [8], [11], [12], [16], [20], [21], [22], and the arXiv numbers of [9], [13], [19], [24], [25]). [9] and [20] truncate authors with "et al." while all others list them in full. [23] is cited for a general statement about closed-loop data coverage; whether it supports that statement I cannot tell from the title.
- **Stage 1 format.** A hypothesis paragraph, preliminary results and a Stage 2 plan with a schedule are present. The dagger for "pre-registered" is non-standard but explained.

---

## One-paragraph verdict

An honest, carefully controlled simulation study with one convincing result (a simulated quadruped with a disabled leg) and a hypothesis that can fail. As a robotics submission it is held back by the gap between that result and the promised demonstration: different robot, different world model, different horizon, a different and much weaker shift, software-injected perturbations, and a method that has not yet been run in the hardware's simulator. The claim that existing approaches fail rests on one short-data variant of one approach, and the closest prior approach is left for Stage 2 after the paper reports it working. The first page tells the reader how the method is built, not what a robot can now do.
