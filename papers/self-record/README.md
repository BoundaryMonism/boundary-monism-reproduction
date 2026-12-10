# The Self-Record: A Testable Criterion for Subjects of Experience

The self-record paper's results come from the package `bmcrit`. Two checks reproduce parts of it now:

```
python papers/self-record/reproduce.py            # both checks, about six minutes
python -m bmcrit.check two_setters                # Appendix B.7
python -m bmcrit.check herce                      # Section 4.1, Appendix E.2
```

- **`two_setters`** solves afresh the two working laws behind the reversed second setter's failure of direction
  (λ = 1 and 0.001) and recomputes its wrong-way change, 1.77; recomputes direction for every candidate in both worlds
  from the stored working laws; reads setting, reading, running and holding from the stored run; recomputes four of
  the selection's regions from the chain and derives the selection at ε = 0.05 and 0.1 from the stored outputs.
- **`herce`** downloads Herce Castañón et al.'s public data from OSF (doi 10.17605/OSF.IO/QYNJG), checks each file's
  SHA-256, and recomputes the ratio of prior-induced criterion shifts (1.56, 95% CI 1.03–2.47), the model values 2.17
  and 0.99, and the neutral-trial accuracies. With OSF unreachable, set `BMCRIT_HERCE_FALLBACK` to a folder holding the
  five files.

## Every number, table and figure

One row per sentence that states a number, and one per table and figure, in the order of the manuscript. Section
numbers, cross-references and citation years are left out of the values. "`check X`" means
`python -m bmcrit.check X` reproduces the row; other rows are to be filled at release.

| Location | What | Values | Reproduction |
|---|---|---|---|
| 2.1 | Nothing in the regulator models a brain; it is small enough for every condition of the rule to be computed exactly, as a finite Markov chain of … | 48,600 | to be filled at release |
| 2.1 | In the regulator's two-regime world the criterion selects the body together with the record, the readings and Σ at ε = 0.01, 0.05 and 0.1 (Section … | 0.01, 0.05, 0.1 | `check regulator` (criterion paper) |
| 2.1 | Figure 1: The rule on the regulator. (**a**) The body B and its label (broken or not), the disturbance W, the record R … | (whole figure) | to be filled at release |
| 2.2 | The *intervention family* multiplies the variance of Y's draws about the tracked quantity by a factor λ > 0, changing the law by which Y's values are … | 0 | to be filled at release |
| 2.2 | Table 1: The five conditions of the loop. | (whole table) | to be filled at release |
| 2.4 | Deep parametric active inference is a worked case (Sandved-Smith et al. 2021): changing the precision its attentional level sets leaves the records' … | 2.5 | to be filled at release |
| 3.1 | The criterion selects the body with the record, the readings and Σ, {B, R, Y, Σ}, at ε = 0.01, 0.05 and 0.1, and no other region containing the body … | 0.01, 0.05, 0.1 | `check regulator` (criterion paper) |
| 3.1 | With the gain held at its two ends, the label's closures differ by 1.25 nats at the bottom of the band, against at most ln 1.1 ≈ 0.095 that the … | 1.25, 1.1, 0.095 | to be filled at release |
| 3.1 | In the two worlds with a single regime, the conditions also hold wherever a thing is selected (in the clear-only world a thing is selected only at ε … | 0.01 | to be filled at release |
| 3.1 | The *oracle variant*, whose Σ steps with the regime directly at matched rates and never reads the readings, has a thing, {B, R, Y}, and fails reading … | 10 | to be filled at release |
| 3.1 | The *reversed variant*, the regulator's rule with its two gains swapped, and the *reversed error-size variant*, which raises its gain as its readings … | 3.5, 0.71 | to be filled at release |
| 3.1 | The *no-difference world*, whose two gains lie 0.1% apart, and the *benign world*, whose disturbance is so gentle that the gain makes no difference … | 0.1 | to be filled at release |
| 3.1 | Observed outside the cases the run was set up to decide, it meets every condition, and its body is broken 0.63 of the time, no less often than at … | 0.63, 0.59, 0.62 | to be filled at release |
| 3.1 | Figure 2: The five conditions on the regulator and its controls. (**a**) Mean gain of the record against the … | (whole figure) | to be filled at release |
| 3.2 | Table 2: Published learning rules in the regulator's world. "Thing" gives the region selected and the tolerances at … | (whole table) | to be filled at release |
| 3.2 | The three positives read the size of single prediction errors, the input of the regulator's error-size variant, and like it they hold the body … | 0.72, 0.78, 0.59, 0.62, 0.19 | to be filled at release |
| 3.3 | A disturbance that relaxes on its own lowers the right edge: with the regulator's parameters, demands oppose exactly for 0.19 ≤ V̄ < 0.86, where the … | 0.19, 0.86, 0.20, 2.24 | to be filled at release |
| 3.3 | Figure 3: Opposed demands. (**a**) Fixed gains that keep the label holding in the noisy regime (gray) and the clear … | (whole figure) | to be filled at release |
| 4.1 | In their public data (Herce Castañón 2019), accuracy fell from 83% at baseline to 69% in both degraded conditions, and the ratio of prior-induced … | 83, 69, 1.56, 95, 1.03, 2.47, 2.17, 0.99 | `check herce` |
| 4.1 | Observers' prior use moves in the model's direction, but the difference in assigned precision is not shown to exceed the 1.21 the bound requires, so … | 1.21 | to be filled at release |
| 4.1 | The equivalence bound is ±10% on judged distance, a 21% change in assigned precision under posterior-belief geometry for nearby stimuli (Figure 4). | 10, 21 | to be filled at release |
| 4.1 | With 15% noise in each observer's measured discrimination ratio, 34 observers give 90% power for two one-sided tests (40 planned), in about 2,000 … | 15, 34, 90, 40, 2,000 | to be filled at release |
| 4.1 | Wei and Körding 2010). | 2010 | to be filled at release |
| 4.1 | Table 3: The predictions. | (whole table) | to be filled at release |
| 4.1 | Figure 4: The similarity contrast, a schematic with no data. Judged distance between two nearby stimuli, relative to … | (whole figure) | to be filled at release |
| 4.3 | With two copies of the rule the criterion selects one thing holding both setters at ε = 0.05 and 0.1 (standing in Appendix B.7), and holding has not … | 0.05, 0.1 | `check two_setters` |
| Appendix A | The label's closure at span τ in a law Q is $$D_Q(\tau) = -\ln \max_{a\in\{0,1\}} \Pr_Q\big(L(\tau)\ne a \,\big\|\, L(0)=a\big),$$ started from the … | 0 | to be filled at release |
| Appendix A | The family $\mathcal{I}$ consists of the interventions λ > 0 that multiply the variance of Y's draws about x by λ, changing the law by which Y's … | 0 | to be filled at release |
| Appendix A | Up to a constant, the Fisher–Rao metric is the only metric with such an invariance, a uniqueness result due to Čencov for finite sample spaces … | 1982 | to be filled at release |
| Appendix B | Seven atoms: the body's strain x on nine points of spacing 0.75 on [−3, 3] plus a broken state (B); the disturbance w and the record's counter-push … | 0.75, 0, 1.5, 48,600 | to be filled at release |
| Appendix B | Regime 0 is noisy and slow (disturbance step 0.002, relaxation 0.001, reading-noise variance 20), regime 1 clear and fast (1, 0.5, 0.02); | 0, 0.002, 0.001, 20, 0.5, 0.02 | to be filled at release |
| Appendix B | C switches at 5 × 10⁻⁴ each way. | 10 | to be filled at release |
| Appendix B | The body relaxes at rate 50 with jitter 0.005, breaks when the strain leaves [−3, 3], and is rebuilt at 2 × 10⁻³. | 50, 0.005, 10 | to be filled at release |
| Appendix B | While B is intact R drifts at K·y, with K the gain Σ sets; while B is broken R relaxes to 0 at rate 1. | 0 | to be filled at release |
| Appendix B | Y refreshes at rate 200 to a draw of the strain plus reading noise, rounded to its grid. | 200 | to be filled at release |
| Appendix B | It rises one level when \|y′ − y\| > 2.25 and otherwise falls one level with probability 0.1. | 2.25, 0.1 | to be filled at release |
| Appendix B | Its levels set the gains 7.07 (level 0, eager) and 0.01 (levels 1 and 2, cautious). | 7.07, 0, 0.01 | to be filled at release |
| Appendix B | The integrity wears at rate 10⁻³ and is repaired at rate 0.05 while B is intact and x = 0. | 10, 0.05, 0 | to be filled at release |
| Appendix B | The label is whether B is broken, with stationary mass 0.194; the tolerance grid is ε = 0.01, 0.05, 0.1, with band tops 5.20, 28.16 and 60.26. | 0.194, 0.01, 0.05, 0.1, 5.20, 28.16, 60.26 | to be filled at release |
| Appendix B | Table (untitled): Columns: Control, Rule, Built to fail | (whole table) | to be filled at release |
| Appendix B | **B.4 The conditions on the regulator.** Read under the working law (I held at 1) over λ ∈ {0.001, 0.01, 0.1, 0.5, 2, 10}; λ = 100 lies outside the … | 0.001, 0.01, 0.1, 0.5, 10, 100 | to be filled at release |
| Appendix B | Table (untitled): Columns: Quantity, Value, Against | (whole table) | to be filled at release |
| Appendix B | The controls' values: oracle, largest TV 8.8 × 10⁻¹² (reading fails), running mass 0; reversed variant, wrong-way change 3.51; reversed error-size … | 8.8, 10, 0, 3.51, 3.50, 0.496, 0.628, 8.3, 3.9 | to be filled at release |
| Appendix B | **B.5 Worlds with one regime.** With C fixed in the noisy regime, {B, R, Y, Σ} is selected at ε = 0.05 and 0.1 and nothing at 0.01, and the … | 0.05, 0.1, 0.01, 0.99 | to be filled at release |
| Appendix B | With C fixed in the clear regime, {B, R, Y} is selected at ε = 0.01 only, with Σ outside the thing as a variable averaged over its band; the label is … | 0.01, 0.042 | to be filled at release |
| Appendix B | **B.6 Numerics.** Stationary laws are solved by two solvers whose results agree to about 10⁻¹²; closures are propagated by a Krylov method and by … | 10 | to be filled at release |
| Appendix B | The two contributions add in log-gain, each over half the regulator's log-range: the gain is 7.07 when both setters are eager, 0.01 when both are … | 7.07, 0.01, 0.266 | to be filled at release |
| Appendix B | The direction bounds at ε = 0.01, 0.05 and 0.1 are 0.036, 0.18 and 0.36 for each candidate, and 0.071, 0.35 and 0.71 for the gain read as one setter. | 0.01, 0.05, 0.1, 0.036, 0.18, 0.36, 0.071, 0.35, 0.71 | `check two_setters` |
| Appendix B | Table (untitled): Columns: World, Candidate, Largest wrong-way change, Direction, Other conditions | (whole table) | `check two_setters` (every row) |
| Appendix B | With two copies, the criterion selects {B, R, Y, Σ, Σ₂} at ε = 0.05 and 0.1, with the regime as its fixed condition, and its band is empty at 0.01. | 0.05, 0.1, 0.01 | `check two_setters` |
| Appendix B | The table's verdicts were computed on the single-self-record regulator's band, from 2.90 to the band tops of B.2. | 2.90 | to be filled at release |
| Appendix B | Holding does, and it has not been read on the two-copy thing's band, which runs from 17.0 to the band tops. | 17.0 | `check two_setters` |
| Appendix C | **C.1 Construction.** Each rule replaces Σ's rule and keeps Σ's place: its state moves jointly with Y's refreshes, gated by I, on 7 to 9 levels … | 0.01, 7.07 | to be filled at release |
| Appendix C | $\ell \leftarrow \ell + (\alpha/2)(1 - e^{\ell}\delta^2)$ with prediction error δ = y′ and gain $k_1 e^{\ell}$. 7 levels. - *Feldman and Friston, Eq. … | 0.632, 0, 100 | to be filled at release |
| Appendix C | The filter's port fails at 7 and 9 levels, because rounding its volatility mean onto levels 1.64 nats apart drags its gain below the rule's; finer … | 1.64 | to be filled at release |
| Appendix C | Piray and Daw's kernel has no fidelity test, and its response to reading noise differs widely from the simulated rule's (largest total-variation … | 0.90, 0.064 | to be filled at release |
| Appendix C | **C.3 Simulation fallbacks.** For the filter and Piray and Daw's learner, reading and direction are read from direct simulation of the published rule … | 16, 60,000, 25,000 | to be filled at release |
| Appendix C | The filter's largest wrong-way change is 3.63 (λ = 0.001), with 3.28 at λ = 100 and 0.36 at λ = 10, against tolerances 0.071, 0.353 and 0.706 at ε = … | 3.63, 0.001, 3.28, 100, 0.36, 10, 0.071, 0.353, 0.706, 0.01, 0.05, 0.1, 0.02 | to be filled at release |
| Appendix C | Piray and Daw's learner sets mean gains of 6.3 to 6.9 at every λ; its largest total-variation shift is 0.064 (standard error 0.049) and its largest … | 6.3, 6.9, 0.064, 0.049, 0.45, 0.30 | to be filled at release |
| Appendix C | **C.4 Selections.** The criterion selects {B, R, Y} for the Sage–Husa port at ε = 0.05 and 0.1, for the Eq. 55 and Feldman–Friston ports at 0.1, and … | 0.05, 0.1 | to be filled at release |
| Appendix C | Every region holding the rule's variable has an empty band: its lower edge (at least 211 time units, and unbounded for the Sage–Husa port, whose … | 211, 121 | to be filled at release |
| Appendix D | For the pair (w, e) the drift matrix is A = [[−a, 0], [−a, −K]] and the noise covariance is [[q, q], [q, q + K²ρ]]. | 0 | to be filled at release |
| Appendix D | The stationary covariance P solves AP + PAᵀ + BBᵀ = 0, which gives P_ww = q/(2a), P_we = q/(2(a + K)), and $$V(K) = P_{ee} = \frac{q}{2(a+K)} + … | 0 | to be filled at release |
| Appendix D | **D.3 The window in the slow-disturbance limit.** For a → 0, V(K) = q/(2K) + Kρ/2 ≤ V̄ exactly when ρK² − 2V̄K + q ≤ 0, that is K ∈ [K₋, K₊] with … | 0 | to be filled at release |
| Appendix D | **D.4 Relaxation and the regulator's values.** With a > 0, V(K) never exceeds q/(2a) as K → 0, the disturbance's own variance, so once V̄ reaches … | 0 | to be filled at release |
| Appendix D | With the regulator's parameters (noisy: q = 0.002, ρ = 20, a = 0.001; clear: q = 1, ρ = 0.02, a = 0.5; each disturbance with variance q/(2a) = 1) the … | 0.002, 20, 0.001, 0.02, 0.5, 0.009, 6.6, 0.19, 0.14, 0.190, 0.856 | to be filled at release |
| Appendix D | The slow-disturbance formula gives 0.200 to 2.236. | 0.200, 2.236 | to be filled at release |
| Appendix E | *Precision check.* On interleaved trials a cue gives a 75:25 prior over two categories whose mean orientations are fixed on either side of the … | 75, 25 | to be filled at release |
| Appendix E | In their public data (Herce Castañón 2019), neutral-trial accuracy in the two experiments with a prior cue (40 observers) was 0.83 at baseline, 0.69 … | 40, 0.83, 0.69 | `check herce` |
| Appendix E | Their noise-blind model, fitted to each of the 60 observers of three experiments, puts the ratio of assigned precisions at a median of about 6; the … | 60, 1.21 | to be filled at release |
| Appendix E | The sensitivity-corrected ratio of criterion shifts is 1.56 (95% CI 1.03–2.47) for the observers, 2.17 for the noise-blind model's simulated choices … | 1.56, 95, 1.03, 2.47, 2.17, 0.99, 1.21 | `check herce` |
| Appendix E | The contrast is informative where the measured ratio exceeds the bound's 1.21; for pairs separated by several posterior standard deviations the … | 1.21, 10, 1.25, 1.35 | to be filled at release |
| Appendix E | Within-condition trials present all 210 quadruples of each condition's ten stimuli, as two pairs, and ask which pair differs more (Maloney and Yang … | 210 | to be filled at release |
| Appendix E | The outcome is the mean of ln k across observers, tested for equivalence within ±ln 1.1 by two one-sided tests. | 1.1 | to be filled at release |
| Appendix E | *Power.* With a scale range of 5 noise units, the low end of the ranges fitted to the example data distributed with the difference-scaling package … | 840, 420, 0.065, 0.01 | to be filled at release |
| Appendix E | At $\sigma_r$ = 0.15, 34 observers give 90% power (40 planned for exclusions); at $\sigma_r$ = 0.10, 19. | 0.15, 34, 90, 40, 0.10, 19 | to be filled at release |
| Appendix E | If the two conditions cannot share a trial, a fallback presents each condition's pairs against a common reference pair shown at baseline; its … | 0.142, 53, 0.15, 38, 0.10 | to be filled at release |
| Appendix E | *Trial budget.* A two-alternative threshold fitted from 140 trials per condition has a standard deviation of 0.095 in its logarithm, so the ratio of … | 140, 0.095, 0.13, 29, 90, 280, 0.09 | to be filled at release |
| Appendix E | The precision check estimates the log ratio of criterion shifts with a standard deviation of 0.21 from 100 biased trials per condition and prior … | 0.21, 100, 0.14, 200, 0.10, 400 | to be filled at release |
| Appendix E | A full session plan is therefore about 840 scaling trials, 280 to 560 threshold trials and 800 precision-check trials per observer, near 2,000 trials … | 840, 280, 560, 800, 2,000 | to be filled at release |
| Appendix F | The implementation reproduces the notebook's trajectories to 4 × 10⁻¹⁶ and the paper's two qualitative results: deviants are detected when focused … | 10 | to be filled at release |
| Appendix F | Level 2, the attentional state, is focused or distracted and sets level 1's likelihood precision, 2 when focused and 0.5 when distracted. | 0.5 | to be filled at release |
| Appendix F | In a variant recorded in the code's comments the agent's expected precision, averaged over its beliefs about its attentional state, sets it; Σ is … | 30 | to be filled at release |
| Appendix F | **F.2 The intervention.** Stimuli are drawn independently, deviant with probability 0.05, in place of the scripted sequence, and each observation … | 0.05 | to be filled at release |
| Appendix F | At the reference λ = 0.5 the observations follow the agent's own likelihood; λ changes the world and leaves the agent's generative model unchanged. | 0.5 | to be filled at release |
| Appendix F | The analogue of the survivable sets fixes the range: λ is admitted where level 1's balanced accuracy reaches 0.6 at some fixed precision, which … | 0.6, 0.7, 0.8 | to be filled at release |
| Appendix F | Each case runs 4,000 replicas of 4,000 steps, and a margin is decided at two standard errors. | 4,000 | to be filled at release |
| Appendix F | Two baselines check the measures: precision held at either level gives exactly zero shift, wrong-way change and running mass, and a replay of Σ's own … | 0.01 | to be filled at release |
| Appendix F | Table F.1: The four conditions computable without a body, at ε = 0.01 / 0.05 / 0.1. The direction bound is ε times the … | (whole table) | to be filled at release |
| Appendix F | Under the released code the mean gain rises with the observations' noise, from 1.32 at λ = 0 to 1.57 at 0.5 and 1.62 at 0.7. | 1.32, 0, 1.57, 0.5, 1.62, 0.7 | to be filled at release |
| Appendix F | Under the expected-precision variant the gain stays between 0.75 and 0.85 and falls with noise by 0.002, about a tenth of a percent of its range: … | 0.75, 0.85, 0.002 | to be filled at release |
| Appendix F | A presentation is 10 steps at λ = 0.5 from a uniform starting belief, with the set precision γ held throughout. | 10, 0.5 | to be filled at release |
| Appendix F | For two nearby stimuli, the records' distance is the Fisher–Rao distance between the distributions of level 1's final belief, computed exactly over … | 1,024 | to be filled at release |
| Appendix F | Table F.2: Distances between two nearby stimuli against the set precision. | (whole table) | to be filled at release |
| Appendix F | The posterior-belief distance moves with the set precision far beyond the ±10% bound. | 10 | to be filled at release |
| Appendix F | In the Gaussian case, with evidence x ∼ N(s, 1), assigned precision a, prior precision π₀ and a record equal to the posterior mean plus noise of … | 0 | to be filled at release |
| Appendix F | In the active-inference model, Gaussian noise of standard deviation 0.5 added to the record's log-odds after the gain makes the record's information … | 0.5 | to be filled at release |
