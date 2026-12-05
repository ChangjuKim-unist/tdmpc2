# Teaser (Fig. 1) study for the IRG extended abstract

Scope: Fig. 1 of 17 more papers close to our topic. The earlier study (`figure_study.md`) already covered SimDist, ASAP, SPI-Active, RMA and TD-MPC2.
- PDFs and page renders are in `figref/teasers/d_<arxiv id>/pg-*.png`.
- Contact sheets of our own assets are in `figref/assets/sheet_strips.png` and `figref/assets/sheet_frames.png`.

## 0. The current teaser, looked at cold

The current teaser is in `stage1_retrain.pdf`, page 1.
- **Layout.** A full-width strip of about 0.17 page. It has 4 Go1 renders, 2 world-model cards, about 9 icons (gauge, clock, lock, pencil, shield, waveform, the θ̂ gauge, the sim card, the "plan exploits model error" sketch), 2 colored lanes and about 35 words of in-figure text in 7-8 pt.
- **It reads as a method schematic, not a picture.** The eye has no single landing point. The outcome contrast (trotting vs fallen Go1) is the most important thing, but it sits in the far-right 15 % at thumbnail size.
- **Every robot image is an illustration.** The caption has to say so ("The Go1 images are illustrations"). The reader sees no evidence in Fig. 1.
- **It repeats the method figure.** The left half (in sim / on the robot / logs) costs a third of the width and only sets up context.
- **The topic words are not visible:** large actuator gap, minutes of logs, not losing what it knows.

## 1. Per-paper notes

Columns: placement/size; content; single message; photo/render/schematic; how the contrast is shown; color; text; caption first sentence.

### Damage / actuator-fault papers (closest)

**Cully et al., Nature 2015, "Robots that can adapt like animals" (1407.3501, preprint p.2)**
- **Placement and content.** Full-width, about 0.33 page. Top row: three photos.
  - (A) a three-legged dog running.
  - (B) the intact hexapod, with 4 white-boxed part labels.
  - (C) a close-up of the broken leg, marked by a **red jagged "starburst" icon**.
- **(D) is a 3D render, not a photo.** Three semi-transparent hexapods each carry the red starburst on the damaged leg, with **blue dotted trajectories** fanning out. Speeds are written on bracket bars (0.11 / 0.30 / 0.22 m/s) and "1st/2nd/3rd trial" labels sit at the robots. A big gray arrow leads to one solid robot walking straight ("Compensatory behavior").
- **Message.** A damaged robot finds a new gait in a few trials, like an animal.
- **Text.** About 20 words in the figure.
- **Caption first sentence.** "With Intelligent Trial and Error, robots, like animals, can quickly adapt to recover from damage."
- **Takeaways for us.**
  - A **rendered** panel was acceptable in a Nature teaser because it is plainly a depiction.
  - The damage locus is marked with one memorable red icon, the same in every view.
  - Dotted trajectories plus measured numbers turn the render into evidence.

**Chatzilygeroudis et al., RAS 2018, Reset-free Trial-and-Error (1610.04213)**
- **Placement and content.** Column width. One overhead photo of an arena, with a multi-exposure of the hexapod moving along numbered targets (1-4). White curved arrows show its path. A small inset (A) shows the damaged robot with the red starburst.
- **Message.** The robot keeps doing its task while it recovers.
- **Text.** 1 label and digits.
- **Caption first sentence.** "A typical experiment with the Reset-free Trial-and-Error (RTE) algorithm."

**DreamFLEX (2502.05817, ICRA-style)**
- **Placement and content.** Column width, about 0.2 page. One outdoor photo with a 5-exposure multi-exposure of the quadruped crossing grass and roots. A **red circle marks the faulty rear-right calf** in every exposure.
- **Message.** It keeps walking on rough ground with a broken joint.
- **Text.** None.
- **Caption first sentence.** "DreamFLEX enables the robot to autonomously detect leg joint faults during locomotion (with the rear right calf joint highlighted by a red circle)."
- **Takeaway for us.** One photo, one marker, no text, and it is still clear.

**AcL (2503.21401)**
- **Placement and content.** Column width, tall (about 0.45 page), 4 boxed panels.
  - (a) Hero: robot frames with a "Fault Motor / Fault Leg" pointer, a red→green curved arrow, and a green timeline bar labeled Normal | Limping | Normal over a thumbnail filmstrip.
  - (b)-(d): gait-transition filmstrips, a load, a push.
- **Text.** About 20 words in the figure.
- **Caption first sentence.** "We propose a deep reinforcement learning controller that ensures stable and robust locomotion for a quadruped robot, even when multiple joints experience control failures."
- **Takeaway for us.** The timeline bar under the frames is good. The four-panel collage is too busy.

**SG-CPG (2609.25687)** — the closest structural template
- **Placement and content.** Full-width under the authors, about 0.17 page. A **2 rows × 5 frames real-photo filmstrip at synchronized times.**
  - Rows are labeled vertically on the left: "CPG-only" and "SG-CPG (ours)".
  - Each frame has a black label box at the bottom-left with a numbered state in color: "1 healthy" and "2 healthy" (white), "3 fault onset" (orange), then "4 yaw | roll towards faulted leg" (orange) → "5 fallen" (red) on the top row, and "4 recovering" (yellow) → "5 restored locomotion" (green) on the bottom row.
  - A small orange marker on the floor at frame 1 marks the start.
- **Message.** Same fault, same moment: one falls, ours recovers.
- **Text.** About 25 words, all inside frame labels.
- **Caption first sentence.** "A Unitree Go2 moving at 0.6 m/s." The second sentence gives the physical gap in numbers: "the FR calf's torque ceiling drops by 92%".
- **Takeaways for us.** This is exactly our claim shape, and the layout costs only about 0.17 page. The colored state words do the storytelling, so no arrows or schematic are needed.

**Dao & Fern 2026, Simulator Adaptation via Proprioceptive Distribution Matching (2604.11090)**
- **No teaser.** Pages 1-2 are text only. This is the closest system-identification paper, and it opens without a picture. That is a reminder that a sys-ID story is hard to show in one image; we should not try to draw the identification itself.

### World-model / planner papers

**Library of Hands (2611.12678)**
- **Placement and content.** Column-width results teaser. A horizontal bar chart with 12 rows grouped by world model:
  - gray = frozen planner, blue = ours, a dashed outline box = "gap to true hand";
  - a right-hand column "Gap closed" gives values in blue (71 %, 100 %, …);
  - a mean row at the bottom.
- **Caption first sentence (bold headline).** "One method closes most of the gap, in simulation and on real-data models."
- **Takeaway for us.** It is honest and simulation-based: the headline is the claim and the plot is the proof. It is ML-venue style. Robotics venues prefer a robot image, but a **small** result panel with the "gap closed" framing could sit inside a robot teaser.

**FOWM, Feng, Hansen et al., CoRL 2023 (2310.16029)**
- **Placement and content.** Fig. 1 is on p.2, full text width, about 0.25 page.
  - Left: a dotted-border loop schematic (online interaction ↔ model learning; buffers, Earth icons, a robot icon).
  - Right: a **3D "planning" plot**. The Q-value curve is drawn on parallel slices along the horizon axis, with a **pink uncertainty band widening with horizon** and orange action points a0, a1, …, aH.
- **Message.** Planning with a learned model must be regularized by uncertainty.
- **Text.** About 25 words in the figure.
- **Caption.** It starts "**Approach.**" and uses colored words matching the figure.
- **Takeaway for us.** This is the one teaser that **draws "the planner exploits model error growing along the horizon"**, which is our failure mode. A small version of that idea could replace our tiny "plan exploits model error" sketch.

**DayDreamer (2206.14176, CoRL 2022)**
- Four photos in a row below the abstract, each with a subcaption (A1 walking, UR5, XArm, Sphero). A scope teaser with no contrast.
- **Caption first sentence.** "To study the applicability of Dreamer for sample-efficient robot learning, we apply the algorithm to learn robot locomotion, manipulation, and navigation tasks from scratch in the real world on 4 robots, without simulators."

### Locomotion showcase papers (visual craft)

**ABS, Agile But Safe (2401.17583, RSS 2024)**
- **Placement and content.** Full-width, about 0.33 page. Seven real-photo filmstrips (a)-(g), 4-8 frames each.
  - **Under every frame is a thin colored bar: green = the agile policy is acting, red = the recovery policy has taken over.**
  - Small speed labels sit in the last frames ("V_avg = 2.1 m/s").
- **Caption.** It explains the color code: "green lines at the bottom indicate the agile policy taking control, and red lines indicate the recovery policy in operation."
- **Takeaway for us.** This is the established visual for a **run-time switch between a capable policy and a safe one**, which is exactly our Guard. It costs about 2 mm of height.

**Gain Tuning Is Not What You Need / ROGER (2510.10759)**
- **Placement and content.** Full-width, about 0.33 page.
  - (a) A **rendered 3D reward landscape** (rainbow surface) with three parameter trajectories: white RL, black constrained RL, brown ROGER. Each ends at a small robot cartoon with a speech-tag ("RL (fall forward)", "Constrained RL (sometime fall)", "ROGER (walk forward)"). A red band marks the constraint-violation region.
  - (b)-(e) Dashed-border photo panels of the real Unitree B1 with multi-exposure and a filmstrip beneath. Small physical annotations (μ ≈ 0.25, "height 4-10 cm").
- **Takeaways for us.** A conceptual metaphor next to evidence. The landscape is eye-catching, but the caption needs 5 lines to decode it, so it is a risk.

**Walk These Ways (2212.03238, CoRL 2022)**
- **Placement and content.** Full-width photo grid.
  - Top row: three large photos, each with a **red-bordered inset** of the failing gait ("Gait 2", red tag) inside the large photo of the succeeding gait ("Gait 1", green tag).
  - Bottom row: 5 small behavior photos with white label boxes.
- **Takeaway for us.** **Picture-in-picture failure inset**: success is the big image and failure is the small red-framed inset. That saves the width of a second row.

**Extreme Parkour (2309.14341, ICRA 2024)**
- **Placement and content.** Full-width photo mosaic in 3 rows.
  - The middle row is a full-width **multi-exposure** (about 8 ghosts) of the robot running an obstacle course.
  - **Red dimension arrows** with white-boxed numbers ("0.8m (2x robot)", "0.5m").
- **Takeaway for us.** One long multi-exposure gives motion and progress, and physical units give scale.

**Learning to Walk in Minutes (2109.11978, CoRL 2021)**
- **Placement and content.** Full text width, about 0.25 page. **A single simulation render** (thousands of red ANYmals on stair terrain). The caption is 7 words: "Thousands of robots learning to walk in simulation."
- **Takeaway for us.** A pure-sim hero image is fine when the image *is* the idea.

**DreamWaQ (2301.10602, ICRA 2023)**
- **Placement and content.** Column width. A dense schematic: networks, observation boxes, a dashed "Training in simulation" region, plus a small green "Zero-shot sim-to-real" strip.
- **Takeaway for us.** This is the anti-pattern: block-diagram teaser, small text, robot tiny. It looks like our current one.

**Lee et al., Science Robotics 2020 (2010.11251)**
- Full-page photo mosaic (1 panorama + 16 tiles), no text, one-sentence caption: "Deployment of the presented locomotion controller in a variety of challenging environments."

**Nagabandi et al., ICLR 2019 (1803.11347)**
- No teaser, even though it has a crippled-leg experiment. ML venue.

## 2. Synthesis

### What makes the strong teasers strong
1. **One hero contrast, same start, same clock.** SG-CPG, SimDist and Walk These Ways show the *same* robot and *same* perturbation, failure vs success.
   - Synchronized frames (SG-CPG) or a shared start make the difference undeniable without arrows.
   - The colored state words ("fault onset", "fallen", "restored locomotion") carry the story.
2. **Motion is shown, not drawn.** Multi-exposure (Extreme Parkour, DreamFLEX, RTE, SPI-Active) or filmstrips (ABS, ASAP, SG-CPG).
   - A long multi-exposure strip reads as "it moves and gets somewhere".
   - A fallen robot in every frame reads as "it is stuck".
3. **The damage has one marker, used everywhere.** Cully's red starburst, DreamFLEX's red circle, AcL's "Fault Leg" pointer. Our orange leg is already this marker; it should be bigger and repeated in every frame, legend-free.
4. **A thin timeline bar shows which controller is acting** (ABS green/red, AcL Normal/Limping). This is the cheapest way to show a *gate* without a diagram.
5. **Little in-figure text.** The strong ones use 0-25 words inside the figure and put the numbers in physical units in the caption (SG-CPG "torque ceiling drops by 92 %", RMA success rates). The caption's first sentence is either the claim (Cully, DreamFLEX, Library of Hands) or the scene (SG-CPG, Learning to Walk in Minutes).
6. **The method is not in Fig. 1.** None of the 22 papers (17 here + 5 earlier) puts a multi-stage method pipeline in the teaser, except DreamWaQ, AcL partially and FOWM. FOWM's is a separate "Approach" figure on p.2. The method figure comes next.
7. **Honest simulation is acceptable.**
   - Learning to Walk in Minutes: pure-sim hero.
   - Cully: render panel.
   - Library of Hands: sim results headline.
   - What matters is that the depicted outcome is real data, from simulation, and labeled.

### Specific to adaptation / damage-recovery papers
- **Structure.** Healthy → damage onset → (baseline fails | ours recovers), with the damage marked on the body.
- **Color code.** Red/orange = fault or failure, green = recovered.
- **Numbers.** A quantitative "how bad is the gap" number appears early (92 % torque drop; "broken leg"; our κ = 0.2 torque limit / disabled leg).
- **Time-to-adapt.** Some show it as numbered trials (Cully "1st/2nd/3rd trial") or a time axis. Ours would be "4 min of logs".

### What to avoid
- **Schematic teasers with more than 6 nodes**, icons for every concept, or two parallel process lanes. These read as clutter at thumbnail size (DreamWaQ, our current one).
- **Robots smaller than about 2 cm in print** when the robot's state is the message.
- **Illustrations that look like results.** If a Go1 render shows a *walking* outcome, readers infer a hardware result. Use Go1 renders only to depict the *setting* (the changed robot), never the *outcome*.

## 3. Three teaser concepts (ranked)

The assets were checked visually.
- `strip_zs.png` / `strip_irg.png`: 4 frames each, tan quadruped, disabled leg orange.
- `irg_chrono.jpg` / `_v2`: a 6-ghost multi-exposure of IRG getting up and walking.
- `f4_{zs,irg}_t{0025..0200}.jpg`: matched frames, white body, orange disabled leg, dark-blue checker floor.
- Go1 renders: `go1_weak` with ghost, `go1_leg` with orange leg, `go1_fallen`.

What does not exist yet: a fine-tuned-dynamics episode render, a no-adaptation multi-exposure strip, and a per-step gate trace.

### Concept 1 (rank 1): "Same fallen start, two futures"

The hero contrast is a sim multi-exposure in the SG-CPG/SimDist pattern, plus an ABS-style gate bar.

```
+--------------+-------------------------------------------------------------------+----------+
| (Go1 render, | FINE-TUNED WORLD MODEL   [multi-exposure, 5-6 ghosts, robot       |  lost    |
|  orange leg, |  (usual)                   flails and stays down near the start]  |  return  |
|  ghost of    |                                         "t = 8 s  still down" (red)|recovered |
|  sim pose)   |-------------------------------------------------------------------|  -35 %   |
| "large       | IRG (ours)               [irg_chrono_v2: gets up -> walks right,  |  ===     |
|  actuator    |                            6 ghosts, ghost alpha rising with t]   |  +55 %   |
|  gap"        |  gate: [====blue retrained=====|g|=====blue======] (thin bar)      | (sim, 3  |
| illustration |   t=0      1 s        2 s        4 s        8 s                    | seeds)   |
+--------------+-------------------------------------------------------------------+----------+
```

- **Size.** Full width, about 0.24 page (2 rows × about 2.3 cm + ticks).
- **Rows.** Both rows start from the **same fallen state**, with the camera fixed and the same time ticks.
- **Color.** Orange disabled leg in every ghost. Top row label in our "fine-tune" orange-red; bottom row in IRG blue.
- **Gate bar (ABS style).** A 2 mm bar under the IRG row: blue where the retrained agent acts, gray where the fallback acts.
  - If the gate never switches in this episode, the bar is all blue. It is still honest and still shows the guard.
  - Alternatively, drop the bar and say "the guard admitted the retrained agent" in the caption.
- **Left panel (optional, about 15 % width).** The existing `go1_leg_c` or `go1_weak` ghost render, captioned "target platform, illustration". It ties the DMControl quadruped to legged robots without implying a hardware result. Drop it if width is tight.
- **Right panel (about 12 % width).** One two-bar inset: lost return recovered under the disabled leg, fine-tuned dynamics vs IRG, using the numbers already in Fig. 2.
  - It is a duplicate of one Fig. 2 group. Alternatively put the numbers in the caption, RMA-style, and drop the inset.
- **In-figure text, about 20 words.** Row labels "Fine-tune the world model on 4 min of logs" and "IRG: identify actuator, retrain in sim, guard". Time ticks. Two state tags, red "still down" and green "walking". "simulation, DMControl quadruped, front-left leg disabled" in small gray at the top-left of the strip.
- **Caption first sentence.** "The same four minutes of logs, used in two ways, from the same fallen start."
  - Second sentence: what the disabled leg is.
  - Third sentence: the numbers.
  - Then one sentence on what IRG does.
  - The last sentence says the frames are one simulated episode per method, chosen as the episode nearest the median return.
- **Assets needed.**
  1. `render_chrono.py run` with the fine-tuned-dynamics agent (d28 saves `BASE` dynamics in `models.pt`; check that it can be loaded into an agent for `--ckpt`). Otherwise use the no-adaptation agent and relabel the row "No adaptation", which is weaker because the claim is about fine-tuning.
  2. `render_chrono.py render` with the same camera and steps as `irg_chrono_v2`, then compose with `fig_chrono_composite.py`.
  3. Optional: log the gate decision per step during the IRG episode, a small change to the run loop.
  4. TikZ: two `\includegraphics` rows, a `\fill` bar, labels.

  EGL on the remote GPU; about 1-2 h total.
- **Why it beats the current one.**
  - One landing point: the eye sees "down vs walking" at thumbnail size.
  - Every pixel of outcome is real (simulated) evidence.
  - It follows the strongest accepted template for fault papers (SG-CPG, SimDist) and the accepted way to show a safety switch (ABS).
  - It frees about 60 % of the current icon load to the method figure.
- **Risks.**
  - The quadruped is a DMControl ant-like body, not a dog-like Go1. The left Go1 render bridges this but must say "illustration".
  - The fine-tuned agent's episode may not look dramatic; it may wiggle rather than fail visibly. Pick the median-return episode and accept what it shows; do not cherry-pick.
  - "Without losing what they already know" is not shown. If needed, add a third, thin row: unchanged robot, IRG gate admits nominal, walks; or say it in the caption.

### Concept 2 (rank 2): "The frozen model is the judge"

A mechanism hero (FOWM/ROGER style) next to a small outcome pair.

```
+-------------------------+------------------------------------------+------------------------+
| 1 THE ROBOT CHANGED     | 2 WHICH ACTUATOR EXPLAINS THE LOGS?      | 3 RESULT (simulation)  |
| [go1_leg render, orange | prediction error of the FROZEN model     | f4_zs_t0200 (down)     |
|  leg, big; "illustr."]  | on held-out logs vs leg strength θ:      |   "fine-tuned: falls"  |
| "4 min of logs" wave    |   U-curve, min at θ̂, dashed admit line  | f4_irg_t0200 (walking) |
|  under the feet         |   lock icon on the curve's title         |   "IRG: walks"         |
|                         |   (inset: fine-tuned model's error       | thin gate bar          |
|                         |    grows along the horizon, red band)    |                        |
+-------------------------+------------------------------------------+------------------------+
```

- **Size.** Full width, about 0.22 page.
- **Middle panel.** This is the novelty: "the frozen model scores physical hypotheses, no simulator rollouts".
  - A pgfplots curve of mean frozen-model prediction error on held-out logs as a function of one actuator parameter (e.g. strength of the disabled leg, 0…1).
  - The minimum is marked θ̂, with a dashed horizontal "admit" threshold.
  - A small red-band inset (FOWM style) shows the fine-tuned model's planned rollout error growing with horizon, which is the failure mode.
- **Assets.**
  - A 1-D sweep of frozen-model error over θ on existing logs. It is cheap: model forward passes only, about 30 min GPU. It is a figure-only analysis and must be marked "등록 안 함" if it goes into the research docs.
  - The two `f4_*_t0200` frames.
  - `go1_leg_c`.
- **In-figure text, about 25 words.** Three panel headers, axis labels, θ̂, "admit".
- **Caption first sentence.** "A frozen world model can tell which actuator changed."
- **Why it beats the current one.** It names the paper's distinct insight in one plot instead of 9 icons, and it still has a robot on both ends.
- **Risks.**
  - It is still a three-panel triptych, which is closer to the current schematic feel.
  - It needs new computation.
  - The U-curve may be flat or multi-modal for some changes; choose the change before looking, the disabled leg.
  - Two plots in a teaser is ML-venue style, and RSS reviewers favor images.

### Concept 3 (rank 3): "Cully-style damaged Go1 with diverging paths"

An illustrative Go1 hero with outcome badges that are simulation numbers.

```
+--------------------------------------------------------------------------------------------+
|                         . . . . (orange dotted) . . . .  [go1_fallen render]  "falls"       |
|  [BIG go1_weak render   .  "fine-tune world model on logs"                                  |
|   with faint sim ghost, .                                                                   |
|   orange weak leg,      . . . . (blue dotted) . . . . . [go1 nominal-pose render x3,       |
|   red starburst on leg] "identify -> retrain in sim -> guard"   ghosted multi-exposure]    |
|   "4 min of logs"                                                "walks"                    |
|  ILLUSTRATION (renders)              badges: "-35 % / +55 % lost return recovered, sim"      |
+--------------------------------------------------------------------------------------------+
```

- **Size.** Full width, about 0.25 page.
- **Content.**
  - One large Go1 render (about 40 % of width) with the starburst on the changed leg.
  - Two dotted paths, Cully panel D style, fanning to the right to a fallen Go1 and a 3-ghost walking Go1.
  - Two numeric badges from the simulation results.
- **Assets.** Existing `go1_weak`, `go1_fallen` and `go1_nominal` renders. A 3-ghost "walking" composite needs posed keyframes from `fig_go1_clean.py`, which are not a policy rollout.
- **Why it could be impressive.** It is the most "magazine" look, with a real robot model large on the page and the classic broken-robot image.
- **Risks (why it ranks last).**
  - The *outcome* images are posed illustrations of a hardware result we do not have. Even labeled, reviewers may read it as overclaiming.
  - The badges mix a Go1 picture with quadruped-sim numbers.
  - Posed walking ghosts look fake next to a real rollout.

## 4. Recommendation

Build Concept 1.
- **Fallbacks.** Its two cheapest degradations still beat the current teaser:
  - (a) no-adaptation instead of fine-tuned in the top row, labeled honestly;
  - (b) no gate bar.
- **Concept 2's U-curve.** If time remains, use it as panel (a) of the method figure, where a mechanism plot belongs. Do not add it to the teaser.
