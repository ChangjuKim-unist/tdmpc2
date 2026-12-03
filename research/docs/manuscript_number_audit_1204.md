# Number audit: `RSS paper/stage1_retrain.tex` against result files (2026-12-04)

Read-only audit. Sources are local only: `research/results/dNN/summary.md` and `summary.json`, `research/results/d14/verdict_raw.txt`, `research/results/d25/u_summary.txt`, the design documents in `research/docs/`, and, for the earlier Go1 project, `~/simdist/docs/`. No GPU job, no ssh, no file in the repository changed.

Result: about 280 numeric items checked. 8 cells are off by one unit (all the same cause), 1 protocol sentence does not match the experiments behind Table I, 2 derived percentages depend on how they are computed, and 4 smaller wording points. Everything else matches its source.

## 1. Mismatches

### 1.1 Rounding: 8 cells off by one unit (same cause in all)

Cause: the value was taken from the one-decimal figure in `summary.md` that ends in .5 and rounded again. The unrounded value in `summary.json` rounds the other way.

| Manuscript location | Manuscript | Source (unrounded) | Correct |
|---|---|---|---|
| Table I, Cheetah one leg x0.5, Consensus mean | +62 | `d16/summary.json` cells/cheetah-run__leg_0.5/CON/diff mean = 61.478 (md: +61.5) | +61 |
| Table I, Cheetah delay 1 step, Consensus mean | +84 | `d16/summary.json` cells/cheetah-run__delay_1/CON/diff mean = 83.458 (md: +83.5) | +83 |
| Table I, Quad. actuators x0.35, Consensus lower bound | -6 | `d10/summary.json` cells/quadruped-run__motor_0.35/CON/diff t[0] = -5.497 (md: -5.5) | -5 |
| Table I, Cheetah friction x0.15, Consensus lower bound | -18 | `d10/summary.json` cells/cheetah-run__friction_0.15/CON/diff t[0] = -17.451 (md: -17.5) | -17 |
| Sec. V-A text, exact dynamics alone, cheetah-friction, lower bound | -251 | `d09/summary.json` A1 "ORA − PRE" t[0] = -250.486 (md: -250.5) | -250 |
| Sec. V-A text, exact dynamics in consensus, cheetah-friction, lower bound | +130 | `d09/summary.json` A1 "CON-ORA − PRE" t[0] = 129.469 (md: +129.5) | +129 |
| Table II, Action-channel model, Leg, lower bound | -17 | `d21/summary.json` quadruped-run__leg_0/AB-BASE t[0] = -16.485 (md: -16.5) | -16 |
| Table II, Action-channel model, Fric., mean | +3 | `d21/summary.json` walker-run__friction_0.15/AB-BASE mean = 2.453 (md: +2.5) | +2 |

No conclusion changes (no sign flips, no bound crosses 0 or -25). Other ".5" cases were checked and are right: Quad. friction Penalty 275.504 -> +276; walker delay Adapted -24.974 -> -25; Table II exact dynamics Act. 47.52 -> +48; delay headroom 0.5252 -> 53 %.

### 1.2 Description mismatch: evaluation episodes per seed (Protocol paragraph)

| Manuscript location | Manuscript | Source |
|---|---|---|
| Sec. V, Protocol: "Each adaptation seed ... is evaluated on 20 target and 5 source episodes" | 20 target + 5 source, stated for all results | Table I and the privileged-identification numbers come from designs 10 and 16, which use **10 target + 3 source** episodes per seed (`design10_deployment_devices_ko.md` lines 24 and 97; `design16_benchmark_extension_ko.md` lines 65 and 78). 20 + 5 holds for designs 20, 21, 22, 25, 26, 27, 28, 29 (Tables II-IV). |

Consequence: the "98-102 % of source-domain return" and the time-fallen fractions (0.10 / 0.35 / 0.12) rest on 3 source and 10 target episodes per seed. The values themselves match.

### 1.3 Derived percentages that depend on the computation

| Manuscript location | Manuscript | Recomputed |
|---|---|---|
| Sec. V-B: consensus closes "7 % (cheetah-friction)" of the distance zero-shot -> exact-dynamics consensus | 7 % | Paired difference on the same episodes (`d09` A1): 13.44 / 175.85 = 7.6 % -> **8 %**. With the 20-episode value of design 06: 13.44 / (571.6 - 400.5) = 7.9 % -> 8 %. 7 % comes out only from the rounded inputs 13 / 176 (this is what `design28_...ko.md` line 412 records) or from unpaired arm means, 13.44 / (584 - 400.5) = 7.3 %. |
| Same sentence: "65 % (cheetah one-leg)" | 65 % | Unpaired arm means (`d16`): (235.7 - 174.2) / (268.3 - 174.2) = 65.3 % -> 65 %. Paired difference from the same summary (exact-dynamics consensus minus zero-shot = +90.6, 2 episodes per seed): 61.48 / 90.57 = 67.9 % -> **68 %**. |

With unpaired means for both ends the pair is 7 % and 65 %; with paired differences it is 8 % and 68 %. The identity of the minimum (cheetah-friction) and maximum (cheetah one-leg) holds either way; the other eight conditions lie at 9-61 %. I found no document that records the 65 % calculation.

### 1.4 Smaller points

| Manuscript location | Manuscript | Source / remark |
|---|---|---|
| Sec. V-C, Routes: true stiffness "passes it by 143 and 103" | 143 | `d27/summary.json`: 841.37 - 697.68 = 143.7 (-> 144); 667.05 - 563.60 = 103.4. 143 is the difference of the rounded table cells (841 - 698), so it agrees with Table III. |
| Abstract: IRG "about halves the falls" | about half | Falls per episode, consensus -> gated: 5.3 -> 2.9 (-45 %), 2.8 -> 1.1 (-61 %), 11.3 -> 3.9 (-65 %) (`d28`, `d25` summaries). In two of the three conditions the reduction is about 60-65 %, so the phrase understates. |
| Footnote, Sec. V-B: "in three mass, friction and actuator conditions from one adapted model, 20 episodes" | three conditions; "one adapted model" | 20-episode exact-dynamics consensus values are in `d06/summary.md` (evaluation seed 2). The three conditions with no later re-measurement are walker mass, quadruped friction, cheetah mass (none is an actuator condition). Exact-dynamics consensus uses no adapted model, so I could not match "from one adapted model" to a source. |
| Sec. V, Protocol: "seed-level t intervals" for the Go1 simulator | seed-level | `design14_go1_exact_dynamics_ko.md` section 5: intervals are over six robots (3 speeds x 2 seeds), 95 %, 5 degrees of freedom. The numbers match. |

### 1.5 Outside the numeric check, but a statement that later results touch

Sec. IV-A ("Torque limit (for hardware, not yet tested)"), Sec. VI ("T2 probes the untested torque-limit model") and Limitations ("not yet for torque limits"). `research/docs/design31_torque_limit_ko.md` section 9.4 (2026-12-04, identification stage, quadruped, seeds 49-64) reports: the registered torque-limit rewrite was admitted in 0 of 16 seeds (error ratio 0.69-0.72); a refined rewrite was admitted in 16 of 16 (0.53-0.56); the stiffness model is also admitted on the torque-limit data (16 of 16, 0.57-0.59). The retraining stage had no summary file locally. Design 31 is outside the 06-29 range I was asked to check; I only read its status.

## 2. Claims whose source I could not find

| Manuscript location | Claim | Where I looked |
|---|---|---|
| Sec. V-C, Routes: identified-stiffness retraining is "not separable from it [the exact-dynamics reference] for the actuators" | statistical statement | Not found as an interval. `d27/summary.md` gives only unpaired means on seeds 1-8 (622 against 564) and per-seed retrained returns 609-636; per-seed exact-dynamics values are not in the local files. `design28_...ko.md` line 429 states it from design 28 values (591-600 against 564), which are a different seed set. |
| Sec. V-B: the calculation behind "65 %" | derived value | No record in `research/docs/` (searched all documents); recomputed in 1.3. |
| Footnote: "from one adapted model" | description | See 1.4. |

## 3. Verified (about 270 items)

| Manuscript location | Values | Source |
|---|---|---|
| Table I, six rows (walker mass, walker friction, quad. friction, cheetah mass, quad. actuators, cheetah friction) | all cells except the two lower bounds in 1.1; 16 seeds, 32 for cheetah friction; penalty coefficient 1; 95 %; bold marks | `d10/summary.md`, `summary.json` |
| Table I, four rows (cheetah one leg, cheetah delay, walker delay, quad. leg off) | all cells except the two means in 1.1 | `d16/summary.md`, `summary.json` |
| "four of ten" harmed; "two of which" in the six; all ten pass no-harm; positive lower bound in eight | counts | Table I sources |
| 46-84 % prediction-error reduction, six conditions, no simulation half, one seed each | r_L 0.46, 0.59, 0.84, 0.83, 0.50, 0.73 | `d01/summary.md` K2b; `design01_...ko.md` lines 35, 40 |
| Each penalty coefficient (0.3, 1, 3) fails no-harm in at least one of six conditions | fails | `d10/summary.md` verdict table |
| Privileged identification + retraining: 669, 726 against 528, 525; 121, 133 (three seeds) against 483, 198 | per-seed means 669.4, 726.1, 121.4, 132.6 | `d16/summary.json` F |
| Source retention 98-102 % | ratios 0.985-1.015 over ten conditions | `d10`, `d16` json (3 source episodes, see 1.2) |
| Time fallen 0.10 / 0.35 / 0.12 (quad. actuators) | 0.095, 0.350, 0.120 | `d10/summary.json` |
| Cheetah-friction stale value: -185, upper bound -120; +176, upper bound +222; 16 seeds, 95 % | -185.09 [.., -119.69]; +175.85 [.., +222.22] | `d09/summary.json` A1 (16 seeds x 2 episodes) |
| Harm vanished at H = 10 and 25 | +173.6 [+92.3, +255.0], +96.1 [+11.0, +181.1] | `d09/summary.md` B |
| Go1 simulator: horizon 25, six robots, falls 18 / 20 / 0 / 0, reward 7 / 18 / 43 / 39, +32 [+26, +38], friction 6 -> 0, 95 % | 7.41, 18.12, 43.17, 39.41; +32.00 [+26.29, +37.71] | `d14/verdict_raw.txt`; `design14_...ko.md` section 11 |
| 45,000 transitions = 15 minutes | 15분 = 45k 스텝 | `~/simdist/docs/design20_lowcap_ko.md` line 29 |
| Table II rows 1-2 and exact-dynamics row (Leg, Act., Fric.); 8 seeds; 97.5 % | all cells | `d22/summary.md`, `summary.json`; `d26/summary.json` (reference means) |
| Table II row 3 (action-channel), 32 seeds, delay 16 | all cells except the two in 1.1 | `d21/summary.json` AB-BASE |
| Table II exact dynamics, Delay +482, 16 seeds, no interval | 735 - 253; +535.5 - 53.8 = 481.7 | `d20/summary.md`, `d21/summary.md` |
| Fitting: 1.00-1.37 times the standard fit | 10,000-update rows, five conditions | `d21/summary.md` section 4.1 tables |
| Data: 20 episodes, half with random-action bursts; closes 11 %, 61 %, 22 %; first two intervals include zero; criterion half in two of three | 0.114, 0.610, 0.216 | `d22/summary.json` reach; `design22_...ko.md` lines 24-27 |
| 200 and 2,000 episodes, eight seeds, 20,000 updates: 6 %, 9 %; 39 %, 40 % | 0.061, 0.094; 0.385, 0.405 | `d26/summary.md`, `summary.json`; `design26_...ko.md` line 70 |
| Table III rows 1-5: 466, 512, 515, 516, 698, 564, 731, 622, 841, 667; eight seeds, four for true stiffness, two episodes for the reference | all cells | `d27/summary.md`, `summary.json` |
| Table III last row: 667, 200 episodes, three seeds | mean of 660, 673, 669 after 100k steps | `d13/summary.md`; `design13_...ko.md` lines 26, 110 |
| Online fine-tuning: drops to 157-298 in all three seeds; 692 after 400 episodes; 0.59 of source return | 298, 157, 187; 692; 562 / 958 | `d13/summary.md`; `d12/summary.md`; `design12_...ko.md` lines 86, 146 |
| Refitting value and policy in imagination worse in four of six | 4/6 | `d03/summary.md` verdict H |
| Table IV, walker delay: 248, 535, 503, +255 [+244, +265], 0.87 -> 0.99; 16 new seeds | 254.60 [243.84, 265.36]; 0.872, 0.992 | `d25/summary.md`, `summary.json` |
| Table IV, quad. leg off and actuators: 504, 750, 736, +232 [+206, +259], 0.80 -> 1.00; 542, 591, 600, +58 [+33, +83], 0.62 -> 1.00 | all cells | `d28/summary.md` |
| Admission ratios 0.43-0.50 and 0.83-1.02; all / none admitted | per condition | `d28/summary.md` |
| Falls 5.3 -> 2.9, 2.8 -> 1.1; effort about +20 % | effort +22 %, +18 % | `d28/summary.md` |
| Retraining controls: 360, 270, 475, 472; 390 [319, 462], 480 [379, 581], 115 [30, 200], 119 [9, 229]; k ~ U[0, 1.5]; same seeds; below consensus (504, 542) | all values | `d29/summary.md`; `design29_...ko.md` line 30 |
| Delay model: beta 0.94-1.01, means of 16 seeds; always-on retention 0.87 | beta 1.00, 0.94, 0.96, 0.96, 1.01, 0.97 | `d21/summary.md` (seeds 1-16); `design25_...ko.md` line 140 states the same range for seeds 33-48 (not in the d25 summary files) |
| Gate keeps 89 %; falls 11.3 -> 3.9; closes 53 %; margin +12 [+0.6, +24]; mass +4.8 [-7.0, +16.5] | 0.888; 0.5252; 12.2 [0.6, 23.8]; 4.78 [-6.98, 16.54] | `d25/summary.md`, `u_summary.txt` |
| Limits (i)-(vi): +71, +195, +180 (eight seeds); 144, 600 below; 0.17-0.74; 1.4-2.7 hours; x0.6 and x0.8 not admitted; 0.13-0.53 for a true 0.35; -2 [-17, +13]; +49 [+29, +69]; one of 32 | all values | `d28/summary.md`; `design28_...ko.md` sections 10.8, 10.9, 11.4-11.6 |
| Abstract: torque limits at 40 %, harms in four of ten, +232 / +58 / +255 | as above | `d14`, `d10`, `d16`, `d25`, `d28` |
| Method and problem settings: ten episodes = 5,000 transitions; 2,000 updates; half of each batch from simulation; margin -25; retention 0.9; admission 0.65 on two held-out episodes, three-step error; 100k retraining steps; gate window 50; self-simulator check would have caught the collapsed agent | settings | `design10_...ko.md` line 22; `design28_...ko.md` sections 1-2.5 and 10.9 |
| Protocol: 5M parameters, H = 3, 512 candidates, 6 iterations; 95 % / 97.5 % levels | settings | `tdmpc2/config.yaml`; summary headers |
| Earlier Go1 project: 0.4 identified as 0.45-0.50; falls 4.1 -> 0.4 per 1000 steps; 50 Hz, tethered desktop GPU, about 30 minutes; expert policy six hours | 4.12 -> 0.43; 29.5 minutes | `~/simdist/docs/research_log_ko.md` row 10, `archive/design_identify_ko.md` line 65, `go1_run_manual_ko.md` line 128, `deployment_go1.md` line 23, `archive/design_prior_coverage_ko.md` line 68; repeated in `design28_...ko.md` lines 414-430 |
| Hardware plan arithmetic: about 225 runs; three to six retrainings; ten episodes of 20-30 s | 3 conditions x 3 adaptations x (10 + 15) = 225; 200-300 s = 3.3-5 minutes | recomputed from the manuscript's own numbers |

## 4. Not checked, and why

- Literature numbers (RMA motor strength +-10 %, SimDist "about half an hour"): compared only with the project's reading notes (`method_identify_retrain_actuator_ko.md` line 140: 0.90-1.10; 32-36 minutes), not with the papers.
- Stage 2 plan values (Table V thresholds, torque-limit level x0.4-x0.6, week numbers): these are design choices, not results. I checked only that they agree with Sec. III (margin 25, retention 0.9, 97.5 %).
- The dagger marks (registered before running): I did not compare document timestamps with run times.
- Raw per-episode data on gpu1/gpu4: not accessed (local machine only). Everything rests on the local summaries.
- Table II exact-dynamics intervals for Leg, Act., Fric.: the means were recomputed from JSON; the interval bounds exist only in `d22/summary.md` at one decimal (none ends in .5).
- "a few minutes" for the ten DMControl episodes: no time conversion in the sources.
