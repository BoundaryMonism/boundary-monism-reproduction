# The Self-Record: A Testable Criterion for Subjects of Experience

Every number, table and figure of the self-record paper comes from the package `bmcrit`, the stored run outputs in
`outputs/`, and the public data of Herce Castañón et al. (downloaded from OSF). These checks reproduce them:

```
python papers/self-record/reproduce.py            # every check below (about 20 minutes on one core)
python papers/self-record/reproduce.py --quick    # smaller recomputations (a few minutes)
python -m bmcrit.check herce                      # one check
```

| Check | Paper | Recomputed from the code or data | Read from the stored outputs |
|---|---|---|---|
| `parameters` | Appendices B.1, C.1, E.2 and F | the constants in the code | — |
| `regulator_conditions` | Sections 2.1, 3.1 and 3.3, Appendices B and D, Figures 2 and 3 | the working law at λ = 1; the window of opposed demands | the loop conditions of the regulator and every control; the need test |
| `regulator` | Section 2.1 (the selection) | as in the criterion paper | as in the criterion paper |
| `two_setters` | Section 4.3, Appendix B.7 | the two working laws behind the failing candidate; direction for every candidate; four regions | the selection |
| `ports` | Section 3.2, Table 2, Appendix C | one region | the selections, time broken and empty bands under every rule |
| `port_clocks` | Section 4.3, Appendix C.4 | the control arm at 256 (full: a memory arm, one of its regions and the arm with the largest rates) | lower edges, band tops and regions of every arm |
| `herce` | Section 4.1, Appendix E.2 | the prior-use ratio (1.56, 95% CI 1.03–2.47), the model values 2.17 and 0.99 and the neutral-trial accuracies, from the OSF data | — |
| `designs` | Section 4.1, Appendix E | the Fisher–Rao ratios, the sample sizes and the precision check's standard deviations; the threshold's standard deviation and the linked design's fit (full run) | the fallback design's standard deviation; the fit of the example data |
| `active_inference` | Section 2.4, Appendix F, Tables F.1 and F.2 | the geometry; one simulated case | Tables F.1 and F.2 |
| `figures` | Figures 1 to 4 | every figure redrawn; its plotted content (coordinates, limits, text) compared with the published figure's, and its pixels with the published image | — |

`herce` downloads the data from OSF (doi 10.17605/OSF.IO/QYNJG) and checks each file's SHA-256; with OSF unreachable,
set `BMCRIT_HERCE_FALLBACK` to a folder holding the five files.

Each check prints every claim with its place in the paper, the reproduced value, the paper's value and PASS, FAIL or
DIFF (a known difference, explained in the output).

## Every number, table and figure

One row per sentence that states a number, and one per table and figure, in the order of the manuscript. Values
leave out section numbers, cross-references and citation years. The columns:

- **Reproduced by**: `check X` is `python -m bmcrit.check X`; "no computation" marks a definition or a description.
- **Output**: the stored output that holds the value.
- **Asserted**: whether the check compares the row's values with the paper. Every row with a computed or declared value
  is compared.

`python -m bmcrit.repro.coverage PAPER.md README.md` lists every number a manuscript prints that no row here gives, and
every row no check compares; both lists are empty for the published text.

| Location | Statement | Values | Reproduced by | Output | Asserted |
|---|---|---|---|---|---|
| 2.1 | Nothing in the regulator models a brain; it is small enough for every condition of the rule to be computed exactly, as a finite Markov chain of 48,600 states whose law … | 48,600 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| 2.1 | In the regulator's two-regime world the criterion selects the body together with the record, the readings and Σ at ε = 0.01, 0.05 and 0.1 (Section 3.1). | 0.01, 0.05, 0.1 | `check regulator` | `outputs/criterion/regulator/` | yes |
| 2.1 | **Figure 1.** The rule on the regulator. (a) The body B and its label (broken or not), the disturbance W, the record R with its gain … | (figure) | `check figures`, `check regulator` | `outputs/figures/self_record/fig1_rule.png` | redrawn, same content |
| 2.2 | **Table 1.** The five conditions of the loop. | (table) | no computation | — | — |
| 2.4 | Deep parametric active inference is a worked case (Sandved-Smith et al. 2021): changing the precision its attentional level sets leaves the records' distance between two … | 2.5 | `check active_inference` | `outputs/self-record/active-inference/` | yes |
| 3.1 | The criterion selects the body with the record, the readings and Σ, {B, R, Y, Σ}, at ε = 0.01, 0.05 and 0.1, and no other region containing the body (Wozniak 2026). | 0.01, 0.05, 0.1 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| 3.1 | With the gain held at its two ends, the label's closures differ by 1.25 nats at the bottom of the band, against at most ln 1.1 ≈ 0.095 that the condition allows. | 1.25, 1.1, 0.095 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| 3.1 | In the two worlds with a single regime, the conditions also hold wherever a thing is selected (in the clear-only world a thing is selected only at ε = 0.01); those … | 0.01 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| 3.1 | The oracle variant, whose Σ steps with the regime directly at matched rates and never reads the readings, has a thing, {B, R, Y}, and fails reading and running: its Σ's … | 10⁻¹¹ | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| 3.1 | The reversed variant, the regulator's rule with its two gains swapped, and the reversed error-size variant, which raises its gain as its readings grow, fail direction, … | 3.5, 0.71 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| 3.1 | The no-difference world, whose two gains lie 0.1% apart, and the benign world, whose disturbance is so gentle that the gain makes no difference to whether the body … | 0.1 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| 3.1 | Observed outside the cases the run was set up to decide, it meets every condition, and its body is broken 0.63 of the time, no less often than at either constant setting … | 0.63, 0.59, 0.62 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| 3.1 | **Figure 2.** The five conditions on the regulator and its controls. (a) Mean gain of the record against the reading-noise multiplier … | (figure) | `check figures`, `check regulator_conditions` | `outputs/figures/self_record/fig2_loop.png` | redrawn, same content |
| 3.2 | **Table 2.** Published learning rules in the regulator's world. "Thing" gives the region selected and the tolerances at which it is … | (table) | `check ports` | `outputs/criterion/ports/` | every entry |
| 3.2 | The three positives read the size of single prediction errors, the input of the regulator's error-size variant, and like it they hold the body poorly: it is broken 0.72 … | 0.72, 0.78, 0.59, 0.62, 0.19 | `check ports` | `outputs/criterion/ports/` | yes |
| 3.3 | A disturbance that relaxes on its own lowers the right edge: with the regulator's parameters, demands oppose exactly for 0.19 ≤ V̄ < 0.86, where the slow-disturbance … | 0.19, 0.86, 0.20, 2.24 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| 3.3 | **Figure 3.** Opposed demands. (a) Fixed gains that keep the label holding in the noisy regime (gray) and the clear regime (gold) … | (figure) 0.19, 0.29, 0.04, 0.59, 0.62, 0.97, 0.32, 0.03, 0.85 | `check figures`, `check regulator_conditions` | `outputs/figures/self_record/fig3_window.png` | redrawn, same content |
| 4.1 | In their public data (Herce Castañón 2019), accuracy fell from 83% at baseline to 69% in both degraded conditions, and the ratio of prior-induced criterion shifts, low … | 83, 69, 1.56, 95, 1.03, 2.47, 2.17, 0.99 | `check herce` | `outputs/self-record/herce/results.json` | yes |
| 4.1 | Observers' prior use moves in the model's direction, but the difference in assigned precision is not shown to exceed the 1.21 the bound requires, so the experiment's own … | 1.21 | `check herce` | `outputs/self-record/herce/results.json` | yes |
| 4.1 | The equivalence bound is ±10% on judged distance, a 21% change in assigned precision under posterior-belief geometry for nearby stimuli (Figure 4). | 10, 21 | `check designs` | `outputs/self-record/designs/` | yes |
| 4.1 | With 15% noise in each observer's measured discrimination ratio, 34 observers give 90% power for two one-sided tests (40 planned), in about 2,000 trials each (Appendix … | 15, 34, 90, 40, 2,000 | `check designs` | `outputs/self-record/designs/` | yes |
| 4.1 | **Table 3.** The predictions. | (table) | no computation | — | — |
| 4.1 | **Figure 4.** The similarity contrast, a schematic with no data. Judged distance between two nearby stimuli, relative to its value at … | (figure) 0.91, 1.1, 1.21 | `check figures`, `check designs` | `outputs/figures/self_record/fig4_contrast.png` | redrawn, same content |
| 4.3 | With two copies of the rule the criterion selects one thing holding both setters at ε = 0.05 and 0.1 (standing in Appendix B.7), and holding has not been read on that … | 0.05, 0.1 | `check two_setters` | `outputs/self-record/two-setters/` | yes |
| 4.3 | Speeding each variable's clock up to 256 times left the variable outside, so the time scaling declared for the ports does not explain the placement (Appendix C.4). | 256 | `check port_clocks` | `outputs/criterion/port-clocks/` | yes |
| Appendix B | Seven atoms: the body's strain x on nine points of spacing 0.75 on [−3, 3] plus a broken state (B); the disturbance w and the record's counter-push r, nine points each … | 0.75 | `check parameters` | `src/bmcrit/regulator/model.py` | yes |
| Appendix B | Σ's level s ∈ {0, 1, 2}; its integrity i ∈ {0, 1} (I); and the reading y on five points of spacing 1.5 (Y): 48,600 states. | 1.5, 48,600 | `check parameters` | `src/bmcrit/regulator/model.py` | yes |
| Appendix B | Regime 0 is noisy and slow (disturbance step 0.002, relaxation 0.001, reading-noise variance 20), regime 1 clear and fast (1, 0.5, 0.02); | 0.002, 0.001, 20, 0.5, 0.02 | `check parameters` | `src/bmcrit/regulator/model.py` | yes |
| Appendix B | C switches at 5 × 10⁻⁴ each way. | 5 × 10⁻⁴ | `check parameters` | `src/bmcrit/regulator/model.py` | yes |
| Appendix B | The body relaxes at rate 50 with jitter 0.005, breaks when the strain leaves [−3, 3], and is rebuilt at 2 × 10⁻³. | 50, 0.005, 2 × 10⁻³ | `check parameters` | `src/bmcrit/regulator/model.py` | yes |
| Appendix B | Y refreshes at rate 200 to a draw of the strain plus reading noise, rounded to its grid. | 200 | `check parameters` | `src/bmcrit/regulator/model.py` | yes |
| Appendix B | It rises one level when \|y′ − y\| > 2.25 and otherwise falls one level with probability 0.1. | 2.25, 0.1 | `check parameters` | `src/bmcrit/regulator/model.py` | yes |
| Appendix B | Its levels set the gains 7.07 (level 0, eager) and 0.01 (levels 1 and 2, cautious). | 7.07, 0.01 | `check parameters` | `src/bmcrit/regulator/model.py` | yes |
| Appendix B | The integrity wears at rate 10⁻³ and is repaired at rate 0.05 while B is intact and x = 0. | 10⁻³, 0.05 | `check parameters` | `src/bmcrit/regulator/model.py` | yes |
| Appendix B | The label is whether B is broken, with stationary mass 0.194; the tolerance grid is ε = 0.01, 0.05, 0.1, with band tops 5.20, 28.16 and 60.26. | 0.194, 0.01, 0.05, 0.1, 5.20, 28.16, 60.26 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| Appendix B | **Table (untitled).** Columns: Control, Rule, Built to fail | (table) | no computation | — | — |
| Appendix B | Read under the working law (I held at 1) over λ ∈ {0.001, 0.01, 0.1, 0.5, 2, 10}; λ = 100 lies outside the family's range, since at that noise some condition has no … | 0.001, 0.01, 0.1, 0.5, 10, 100 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| Appendix B | **Table (untitled).** Columns: Quantity, Value, Against | (table) | `check regulator_conditions` | `outputs/self-record/regulator/` | every entry |
| Appendix B | The controls' values: oracle, largest TV 8.8 × 10⁻¹² (reading fails), running mass 0; reversed variant, wrong-way change 3.51; reversed error-size variant, 3.50 … | 8.8 × 10⁻¹², 3.51, 3.50, 0.496, 0.628, 8.3 × 10⁻⁴, 3.9 × 10⁻⁵ | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| Appendix B | With C fixed in the noisy regime, {B, R, Y, Σ} is selected at ε = 0.05 and 0.1 and nothing at 0.01, and the conditions hold there (largest TV 0.99). | 0.05, 0.1, 0.01, 0.99 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| Appendix B | With C fixed in the clear regime, {B, R, Y} is selected at ε = 0.01 only, with Σ outside the thing as a variable averaged over its band; the label is degenerate above, … | 0.01, 0.042 | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| Appendix B | Stationary laws are solved by two solvers whose results agree to about 10⁻¹²; closures are propagated by a Krylov method and by uniformization, which agree to 10⁻¹¹ nats … | 10⁻¹², 10⁻¹¹ | `check regulator_conditions` | `outputs/self-record/regulator/` | yes |
| Appendix B | The two contributions add in log-gain, each over half the regulator's log-range: the gain is 7.07 when both setters are eager, 0.01 when both are cautious and 0.266 when … | 7.07, 0.01, 0.266 | `check two_setters` | `outputs/self-record/two-setters/` | yes |
| Appendix B | The direction bounds at ε = 0.01, 0.05 and 0.1 are 0.036, 0.18 and 0.36 for each candidate, and 0.071, 0.35 and 0.71 for the gain read as one setter. | 0.01, 0.05, 0.1, 0.036, 0.18, 0.36, 0.071, 0.35, 0.71 | `check two_setters` | `outputs/self-record/two-setters/` | yes |
| Appendix B | **Table (untitled).** Columns: World, Candidate, Largest wrong-way change, Direction, Other conditions | (table) | `check two_setters` | `outputs/self-record/two-setters/` | every entry |
| Appendix B | With two copies, the criterion selects {B, R, Y, Σ, Σ₂} at ε = 0.05 and 0.1, with the regime as its fixed condition, and its band is empty at 0.01. | 0.05, 0.1, 0.01 | `check two_setters` | `outputs/self-record/two-setters/` | yes |
| Appendix B | The table's verdicts were computed on the single-self-record regulator's band, from 2.90 to the band tops of B.2. | 2.90 | `check two_setters` | `outputs/self-record/two-setters/` | yes |
| Appendix B | Holding does, and it has not been read on the two-copy thing's band, which runs from 17.0 to the band tops. | 17.0 | `check two_setters` | `outputs/self-record/two-setters/` | yes |
| Appendix C | Each rule replaces Σ's rule and keeps Σ's place: its state moves jointly with Y's refreshes, gated by I, on 7 to 9 levels placed where the rule's map to the gain gives … | 0.01, 7.07 | `check parameters` | `src/bmcrit/ports/rules.py` | yes |
| Appendix C | Hierarchical Gaussian filter (Mathys et al. 2014): two levels with fixed believed input noise, level 1 at its steady state given the volatility mean μ₂, gain √(exp(κμ₂ + … | 0.632 | `check ports` | `outputs/criterion/ports/` | yes |
| Appendix C | Piray and Daw's learner (Piray and Daw 2021), a particle filter over volatility and stochasticity with 100 particles. | 100 | `check ports` | `outputs/criterion/ports/` | yes |
| Appendix C | The filter's port fails at 7 and 9 levels, because rounding its volatility mean onto levels 1.64 nats apart drags its gain below the rule's; finer levels exceed the … | 1.64 | `check ports` | `outputs/criterion/ports/` | yes |
| Appendix C | Piray and Daw's kernel has no fidelity test, and its response to reading noise differs widely from the simulated rule's (largest total-variation shift 0.90 on the kernel … | 0.90, 0.064 | `check ports` | `outputs/criterion/ports/` | yes |
| Appendix C | For the filter and Piray and Daw's learner, reading and direction are read from direct simulation of the published rule in the regulator's world (Gillespie simulation of … | 16, 60,000, 25,000 | `check ports` | `outputs/criterion/ports/` | yes |
| Appendix C | The filter's largest wrong-way change is 3.63 (λ = 0.001), with 3.28 at λ = 100 and 0.36 at λ = 10, against tolerances 0.071, 0.353 and 0.706 at ε = 0.01, 0.05 and 0.1 … | 3.63, 0.001, 3.28, 100, 0.36, 10, 0.071, 0.353, 0.706, 0.01, 0.05, 0.1, 0.02 | `check ports` | `outputs/criterion/ports/` | yes |
| Appendix C | Piray and Daw's learner sets mean gains of 6.3 to 6.9 at every λ; its largest total-variation shift is 0.064 (standard error 0.049) and its largest wrong-way change 0.45 … | 6.3, 6.9, 0.064, 0.049, 0.45, 0.31 | `check ports` | `outputs/criterion/ports/` | yes |
| Appendix C | The criterion selects {B, R, Y} for the Sage–Husa port at ε = 0.05 and 0.1, for the Eq. 55 and Feldman–Friston ports at 0.1, and for the blind control at 0.05 and 0.1; … | 0.05, 0.1 | `check ports` | `outputs/criterion/ports/` | yes |
| Appendix C | Every region holding the rule's variable has an empty band: its lower edge (at least 210 time units, and unbounded for the Sage–Husa port, whose projected chain does not … | 210, 121 | `check ports` | `outputs/criterion/ports/` | yes |
| Appendix C | With the clock of the Sage–Husa, Eq. 55 or Feldman–Friston variable sped up to 256 times, each of the four regions evaluated that hold the body and the variable, alone or with R or Y, still has an empty band, because the variable settles at a different level in each reading regime and the regimes switch slowly. | 256 | `check port_clocks` | `outputs/criterion/port-clocks/` | yes |
| Appendix C | With the rule's memory shortened 256 times the band opens for the Eq. 55 and Feldman–Friston rules at ε = 0.1, and {B, R, Y} is still selected. | 256, 0.1 | `check port_clocks` | `outputs/criterion/port-clocks/` | yes |
| Appendix C | The regulator's own Σ lies inside its thing because {B, R, Y} fails to hold the label once Σ stops reacting. | (none) | `check port_clocks` | `outputs/criterion/port-clocks/` | yes |
| Appendix C | Slowing that Σ empties its band tolerance by tolerance, and at 256 times slower no region among those evaluated is selected. | 256 | `check port_clocks` | `outputs/criterion/port-clocks/` | yes |
| Appendix D | With the regulator's parameters (noisy: q = 0.002, ρ = 20, a = 0.001; clear: q = 1, ρ = 0.02, a = 0.5; each disturbance with variance q/(2a) = 1) the best gains are … | 0.002, 20, 0.001, 0.02, 0.5, 0.009, 6.6, 0.19, 0.14, 0.190, 0.856 | `check regulator_conditions` | `outputs/self-record/regulator/ (window: recomputed)` | yes |
| Appendix D | The slow-disturbance formula gives 0.200 to 2.236. | 0.200, 2.236 | `check regulator_conditions` | `outputs/self-record/regulator/ (window: recomputed)` | yes |
| Appendix E | On interleaved trials a cue gives a 75:25 prior over two categories whose mean orientations are fixed on either side of the boundary; the shift of the decision criterion … | 75, 25 | `check parameters` | `src/bmcrit/designs/similarity.py` | yes |
| Appendix E | In their public data (Herce Castañón 2019), neutral-trial accuracy in the two experiments with a prior cue (40 observers) was 0.83 at baseline, 0.69 at low contrast and … | 40, 0.83, 0.69 | `check herce` | `outputs/self-record/herce/results.json` | yes |
| Appendix E | Their noise-blind model, fitted to each of the 60 observers of three experiments, puts the ratio of assigned precisions at a median of about 6; the model infers the … | 60, 1.21 | `check herce` | `outputs/self-record/herce/results.json` | yes |
| Appendix E | The sensitivity-corrected ratio of criterion shifts is 1.56 (95% CI 1.03–2.47) for the observers, 2.17 for the noise-blind model's simulated choices on the same trials … | 1.56, 95, 1.03, 2.47, 2.17, 0.99, 1.21 | `check herce` | `outputs/self-record/herce/results.json` | yes |
| Appendix E | The contrast is informative where the measured ratio exceeds the bound's 1.21; for pairs separated by several posterior standard deviations the Fisher–Rao distance in … | 1.21, 10, 1.25, 1.35 | `check designs` | `outputs/self-record/designs/` | yes |
| Appendix E | Within-condition trials present all 210 quadruples of each condition's ten stimuli, as two pairs, and ask which pair differs more (Maloney and Yang 2003; | 210 | `check parameters` | `src/bmcrit/designs/power.py` | yes |
| Appendix E | The outcome is the mean of ln k across observers, tested for equivalence within ±ln 1.1 by two one-sided tests. | 1.1 | `check parameters` | `src/bmcrit/designs/power.py` | yes |
| Appendix E | With a scale range of 5 noise units, the low end of the ranges fitted to the example data distributed with the difference-scaling package (Knoblauch and Maloney 2008), … | 840, 420, 0.065, 0.01 | `check designs` | `outputs/self-record/designs/` | yes |
| Appendix E | At σ_r = 0.15, 34 observers give 90% power (40 planned for exclusions); at σ_r = 0.10, 19. | 0.15, 34, 90, 40, 0.10, 19 | `check designs` | `outputs/self-record/designs/` | yes |
| Appendix E | If the two conditions cannot share a trial, a fallback presents each condition's pairs against a common reference pair shown at baseline; its per-observer standard … | 0.142, 53, 0.15, 38, 0.10 | `check designs` | `outputs/self-record/designs/` | yes |
| Appendix E | A two-alternative threshold fitted from 140 trials per condition has a standard deviation of 0.095 in its logarithm, so the ratio of two thresholds has σ_r ≈ 0.13 (about … | 140, 0.095, 0.13, 29, 90, 280, 0.09 | `check designs` | `outputs/self-record/designs/` | yes |
| Appendix E | The precision check estimates the log ratio of criterion shifts with a standard deviation of 0.21 from 100 biased trials per condition and prior direction, 0.14 from 200 … | 0.21, 100, 0.14, 200, 0.10, 400 | `check designs` | `outputs/self-record/designs/` | yes |
| Appendix E | A full session plan is therefore about 840 scaling trials, 280 to 560 threshold trials and 800 precision-check trials per observer, near 2,000 trials over three sessions. | 840, 280, 560, 800, 2,000 | `check parameters` | — | yes |
| Appendix F | The implementation reproduces the notebook's trajectories to 4 × 10⁻¹⁶ and the paper's two qualitative results: deviants are detected when focused and missed when … | 4 × 10⁻¹⁶ | `check active_inference` | `outputs/self-record/active-inference/` | yes |
| Appendix F | Level 2, the attentional state, is focused or distracted and sets level 1's likelihood precision, 2 when focused and 0.5 when distracted. | 0.5 | `check parameters` | `src/bmcrit/active_inference/model.py` | yes |
| Appendix F | Stimuli are drawn independently, deviant with probability 0.05, in place of the scripted sequence, and each observation equals the stimulus with probability 1 − λ/2. | 0.05 | `check parameters` | `src/bmcrit/active_inference/model.py` | yes |
| Appendix F | At the reference λ = 0.5 the observations follow the agent's own likelihood; λ changes the world and leaves the agent's generative model unchanged. | 0.5 | `check parameters` | `src/bmcrit/active_inference/model.py` | yes |
| Appendix F | The analogue of the survivable sets fixes the range: λ is admitted where level 1's balanced accuracy reaches 0.6 at some fixed precision, which admits λ ≤ 0.7 (λ = 0.8 … | 0.6, 0.7, 0.8 | `check active_inference` | `outputs/self-record/active-inference/` | yes |
| Appendix F | Each case runs 4,000 replicas of 4,000 steps, and a margin is decided at two standard errors. | 4,000 | `check parameters` | `src/bmcrit/active_inference/model.py` | yes |
| Appendix F | Two baselines check the measures: precision held at either level gives exactly zero shift, wrong-way change and running mass, and a replay of Σ's own trajectory at the … | 0.01 | `check active_inference` | `outputs/self-record/active-inference/` | yes |
| Appendix F | **Table F.1.** The four conditions computable without a body, at ε = 0.01 / 0.05 / 0.1. The direction bound is ε times the spread of … | (table) | `check active_inference` | `outputs/self-record/active-inference/` | every entry |
| Appendix F | Under the released code the mean gain rises with the observations' noise, from 1.32 at λ = 0 to 1.57 at 0.5 and 1.62 at 0.7. | 1.32, 1.57, 0.5, 1.62, 0.7 | `check active_inference` | `outputs/self-record/active-inference/` | yes |
| Appendix F | Under the expected-precision variant the gain stays between 0.75 and 0.85 and falls with noise by 0.002, about a tenth of a percent of its range: direction holds, though … | 0.75, 0.85, 0.002 | `check active_inference` | `outputs/self-record/active-inference/` | yes |
| Appendix F | A presentation is 10 steps at λ = 0.5 from a uniform starting belief, with the set precision γ held throughout. | 10, 0.5 | `check parameters` | `src/bmcrit/active_inference/model.py` | yes |
| Appendix F | For two nearby stimuli, the records' distance is the Fisher–Rao distance between the distributions of level 1's final belief, computed exactly over all 1,024 observation … | 1,024 | `check active_inference` | `outputs/self-record/active-inference/` | yes |
| Appendix F | **Table F.2.** Distances between two nearby stimuli against the set precision. | (table) | `check active_inference` | `outputs/self-record/active-inference/` | every entry |
| Appendix F | The posterior-belief distance moves with the set precision far beyond the ±10% bound. | 10 | `check active_inference` | `outputs/self-record/active-inference/` | yes |
| Appendix F | In the active-inference model, Gaussian noise of standard deviation 0.5 added to the record's log-odds after the gain makes the record's information depend on γ, by 6 to … | 0.5 | `check active_inference` | `outputs/self-record/active-inference/` | yes |
