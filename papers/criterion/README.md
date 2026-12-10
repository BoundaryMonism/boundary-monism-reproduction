# A Dynamical Criterion for Individuation in Markov Chains

The criterion paper's results come from the package `bmcrit`. Two checks reproduce parts of it now:

```
python papers/criterion/reproduce.py              # both checks, about six minutes
python -m bmcrit.check textbook                   # Table 4
python -m bmcrit.check regulator                  # Section 8.7, Appendix E, Table E1
```

- **`textbook`** propagates the barrier and Hasselmann chains afresh, evaluates every textbook case at the five grid
  tolerances, computes admission intervals on [0.005, 0.499), and scores agreement with the expected answers (88 of
  110). The slaving chains have 1,800 states and take about an hour each to propagate; their verdicts are evaluated
  afresh from the stored propagations in `outputs/criterion/textbook/`, and one direct propagation checks the stored
  curves.
- **`regulator`** recomputes, from the chain, two of the regulator's regions and every region holding I or C whose
  projected chain has at most 1,500 states, and checks them against the stored outputs. It then derives, from the
  stored outputs, the selection among all 64 regions containing B in the regulator, the error-size variant and the
  oracle variant, every entry of Table E1, and the values reported for the selected regions.

## Every number, table and figure

One row per sentence that states a number, and one per table and figure, in the order of the manuscript. Section
numbers and cross-references are left out of the values. "`check X`" means `python -m bmcrit.check X` reproduces the
row; other rows are to be filled at release.

| Location | What | Values | Reproduction |
|---|---|---|---|
| A Dynamical Criterio | When the label's two values leak equally, interaction removes two-part regions whose cut randomizes the label above ε ≈ 0.366. | 0.366 | to be filled at release |
| 1 | When the label's two values leak equally, it removes a two-part region whose cut law turns the label into a coin flip once $\varepsilon$ exceeds … | 0.366 | to be filled at release |
| 1 | On three textbook systems whose expected answers were read from their literatures before any chain was built, and scored once before the criterion … | 88, 110, 20, 22 | to be filled at release |
| 2.2 | The *generator* $Q$ gives the jump rate $Q(x, y) \ge 0$ from $x$ to $y \ne x$; it is restricted to one closed communicating class, on which it is … | 0 | to be filled at release |
| 2.2 | X \to \{0, 1, *\}$ of the core's atoms; | 0 | to be filled at release |
| 2.2 | $A_a = \ell^{-1}(a)$ for $a \in \{0, 1\}$, and the *tie states* $\ell^{-1}(*)$ belong to neither set. | 0 | to be filled at release |
| 2.2 | *The ball.* The atoms are the ball's position $x$ on ten sites spanning a double well of barrier 5 at temperature 0.5, and a tilt $t$ with two … | 0.5 | to be filled at release |
| 2.4 | Q') = \min_{a \in \{0,1\}} D_a(\tau; | 0 | to be filled at release |
| 2.4 | For a label without tie states, stationarity gives $\pi(A_0)\big(1 - P_{\mu_0}(L_\tau = 0)\big) = \pi(A_1)\big(1 - P_{\mu_1}(L_\tau = 1)\big)$ at … | 0 | to be filled at release |
| 2.5 | Figure 1: The three modifications on a schematic chain with a two-atom region and a three-atom environment. (**a**) The … | (whole figure) | to be filled at release |
| 2.5 | Table 1: The criterion at a glance. Thresholds are given with the reading of $\varepsilon$ they use (Definition 5). | (whole table) | to be filled at release |
| 2.6 | The criterion has four declared choices: the balanced marginal $c_S$, the floor's constant $\ln 2$ (Section 3), a cap of 400 sampled spans per … | 400, 10 | to be filled at release |
| 3 | For the ball in the fixed bowl at $\varepsilon = 0.05$, the ball settles inside a well within about $0.13$ time units and still shows its starting … | 0.05, 0.13, 0.95, 622.8, 1.1 \times 10^4, 0.128 | to be filled at release |
| 3.1 | $\tau_{\mathrm{hi}}(\varepsilon) = \sup\{\tau > 0 : | 0 | to be filled at release |
| 3.1 | D_{\mathrm{cl}}(s) \ge \ln(1/\varepsilon) \text{ for all } s \in (0, \tau]\}$, the longest span over which the label holds at tolerance $\varepsilon$. | 0 | to be filled at release |
| 3.1 | Several chains of Section 8 are non-reversible; on every stored closure curve $D_{\mathrm{cl}}$ rises nowhere by more than $10^{-6}$ relative and … | 10 | to be filled at release |
| 3.2 | The *candidate spans* are $$ \Gamma^0_\varepsilon(S) = \{\tau_{\mathrm{hi}} (1+\varepsilon)^{-i} : i = 0, \dots, n\} \cup \{t_0\}, \qquad n = \lfloor … | 0, 400 | to be filled at release |
| 3.2 | Early fast leaks from the restricted ensemble pull the ratio below 1 and counted returns push it above; on the designed cases it lies between 0.53 … | 0.53, 2.00, 0.05 | to be filled at release |
| 3.2 | Neither remark enters a verdict, and the assumption behind them can fail: the ratio of projected to full-chain exit times runs from 0.024 to 1.67 … | 0.024, 1.67 | to be filled at release |
| 3.2 | Taken from the full killed chain, the lower edge would follow the environment's slowest motion: on the ball under a slowly flipping tilt it rises to … | 10, 300 | to be filled at release |
| 3.3 | In the region's projected chain, $t_L$ is the relaxation time of the mode whose eigenfunction has the largest $\pi_S$-weighted correlation with the … | 10 | to be filled at release |
| 4.2 | $F$ keeps its starting value while the region and $A$ move as under $Q_r$. - With $Y_{\bar F}$ the parents outside $F$, the *gate* is $$ … | 0 | to be filled at release |
| 4.3 | The statement is an argument, unquantified (Appendix B); every computed instance has an empty band, with $\mathrm{TV}_\emptyset$ from 0.496 to 1.000 … | 0.496, 1.000 | to be filled at release |
| 4.4 | Figure 2 shows the ball's well in four bowls at $\varepsilon = 0.05$. | 0.05 | to be filled at release |
| 4.4 | - (**a**) *Fixed bowl.* Every drive law equals the chain's law, and the band is $[0.128, 622.8]$. - (**b**) *A strong tilt flipping at rate … | 0.128, 622.8, 10, 5.0 \times 10^4, 0.996 | to be filled at release |
| 4.4 | The frozen law misses the leak at the top by $2.75$ nats, the averaged law by $-2.30$, and the gate fails: the band is empty (Remark 4). - (**c**) *A … | 2.75, 2.30, 30 | to be filled at release |
| 4.4 | It picks neither well ($\mathrm{TV}_\emptyset = 4 \times 10^{-6}$), and neither limit reproduces the leak (misses of $0.42$ and $-1.56$ nats at the … | 4 \times 10^{-6}, 0.42, 1.56 | to be filled at release |
| 4.4 | The leak rate is constant from span $24.6$ to the top, so the label places itself, and the band is $[24.59, 326.5]$: the tilt modulates the barrier … | 24.6, 24.59, 326.5, 0.316, 8 \times 10^{-5}, 0.126, 661.3 | to be filled at release |
| 4.4 | Figure 2: The ball's closure exponent $D_{\mathrm{cl}}(\tau)$ at $\varepsilon = 0.05$ with the frozen-drive, … | (whole figure) | to be filled at release |
| 5.1 | Q_r) \le 0$, a zero tolerance that removes every region whose replaced law raises that value's leak at all. | 0 | to be filled at release |
| 5.1 | The supply barely distinguishes lit from unlit ($\mathrm{TV}_\emptyset = 0.0053$) and the leak rate is constant near the top, so the flame has a (b) … | 0.0053, 3.06, 8.52, 0.05 | to be filled at release |
| 5.1 | Own return excludes it: with the supply's reaction removed the flame leaks faster, and $\Delta_{\mathrm{law}}$ runs from $0.057$ to $0.320$ against … | 0.057, 0.320, 1.05, 0.0488 | to be filled at release |
| 5.1 | With the supply held fixed the flame is admitted at $\varepsilon = 0.02$, $0.05$ and $0.1$. | 0.02, 0.05, 0.1 | to be filled at release |
| 5.2 | The Bayes error of the label given its parents is $$ P_e(L \mid e_{\mathrm{pa}}) = 1 - \sum_y \max_{a \in \{0, 1, *\}} \pi_r(L = a,\ e_{\mathrm{pa}} … | 0 | to be filled at release |
| 5.2 | The region is *environment-held* at $\varepsilon$ when $\min_{a \in \{0,1\}} \pi_r(A_a) > \varepsilon$ and $P_e \le \varepsilon$; it is then not … | 0 | to be filled at release |
| 5.3 | Consider a follower of a frozen driver: a region with one part, whose driver reads nothing from it, so that $Q_r = Q$ and $\Delta_{\mathrm{law}} … | 0 | to be filled at release |
| 5.3 | Table 2 gives three designed cases; their computed admission intervals on the scan $[0.005, 0.499)$ equal the intervals the proposition predicts. | 0.005, 0.499 | to be filled at release |
| 5.3 | Table 2: Followers of a frozen driver (designed cases). | (whole table) | to be filled at release |
| 5.3 | The computed ratios, 0.60, 0.97 and 1.04, are of order one; the last lies just above what the picture gives. | 0.60, 0.97, 1.04 | to be filled at release |
| 6.1 | If the two values leak equally there, $\delta(\tau_{\mathrm{hi}}) = \ln(1/\varepsilon) - \ln 2$, and $S$ fails interaction at every $\varepsilon$ in … | 0.366 | to be filled at release |
| 6.1 | For a label without tie states, flux balance (Section 2.4) gives $\min_a \ell_a = r\varepsilon$, with $r$ the ratio of the smaller mass to the … | 0.4 | to be filled at release |
| 6.1 | The slaving label of Section 8.2 is symmetric, so its two values leak equally, and the ceiling removed this pair above $\varepsilon = 0.366$ in both … | 0.366 | to be filled at release |
| 7 | For the ball in the fixed bowl, $D_{\mathrm{cl}} - D(Q_{\mathrm{avg}}) = 0$ at $\tau_{\mathrm{hi}}$. | 0 | to be filled at release |
| 7 | For the ball under the weak, slowly flipping tilt it is $0.059 > \ln 1.05$ at $\tau_{\mathrm{hi}}$, although the tilt does not pick the well ($P_e = … | 0.059, 1.05, 0.342 | to be filled at release |
| 7 | The place of an atom in a fixed trap is a degenerate label; when the trap's place is a variable that predicts the atom's, the copy test excludes the … | 10 | to be filled at release |
| 7 | $\mathrm{TV}_\emptyset = 1.000$). | 1.000 | to be filled at release |
| 7 | A bound pair holds its binding internally: two particles on a ring of eight sites are bound when adjacent, the label reads both, and the pair is … | 0.05, 0.1, 0.2 | to be filled at release |
| 8.1 | Table 3: The case families and what each can show. | (whole table) | to be filled at release |
| 8.2 | On three textbook systems the criterion agrees with 88 of 110 scored verdicts. | 88, 110 | `check textbook` |
| 8.2 | Twenty of the 22 disagreements are the two intermediate regimes of a fluctuating barrier, where it agrees with none; without those regimes it agrees … | 22, 88, 90 | to be filled at release |
| 8.2 | Each scored region's admission and each case's selection at the five grid tolerances give 110 scored verdicts (Table 4). | 110 | `check textbook` |
| 8.2 | Table 4: Textbook cases: admission on the grid $\varepsilon \in \{0.01, 0.02, 0.05, 0.1, 0.2\}$, admission interval on … | (whole table) | `check textbook` (every row recomputed) |
| 8.2 | The departures are these. - *Intermediate barrier, 20 verdicts.* The criterion admits and selects the particle's well at every tolerance, placed by … | 20, 0.018, 0.036 | to be filled at release |
| 8.2 | The band's top lies at 0.003 to 0.17 of the label's exit time, and over the band the barrier switches on average at most about 0.2 times. | 0.003, 0.17, 0.2 | to be filled at release |
| 8.2 | The disagreement marks a limit of scope: over the spans the criterion scans, the barrier is a fixed condition of the well, and the expected answer is … | 0.01, 0.270, 0.133, 0.302, 0.366 | to be filled at release |
| 8.2 | The follower alone has an empty band at every tolerance: the driver's flips are its exits, and the driver distinguishes its values … | 0.992 | to be filled at release |
| 8.2 | The slow variable is admitted with the weather outside, its label placing itself: the weather causes the escapes without distinguishing the wells … | 0.0006, 0.44, 0.96 | to be filled at release |
| 8.2 | *Grid refinement.* Halving the grid spacing of every continuous coordinate changes no verdict and no selection in the 100 grid verdicts compared; … | 100, 0.0009 | to be filled at release |
| 8.2 | Two resolutions give no convergence order, and the slow variable's spans move by up to 36%, so they are not converged values, although its verdicts … | 36 | to be filled at release |
| 8.2 | Figure 3: The output: one bar per region over $\varepsilon$ from 0.005 to 0.5, filled where admitted, with selections … | (whole figure) | to be filled at release |
| 8.3 | The grains are Curie–Weiss spins under Glauber dynamics, $N = 2$ to $10$, $\beta J \in \{0.1, 0.5, 1, 1.5, 2, 3\}$, each spin its own part, with the … | 10, 0.1, 0.5, 1.5, 0 | to be filled at release |
| 8.3 | The mean-field barrier per spin is $0.115$, $0.327$ and $0.809$ at $\beta J = 1.5$, $2$ and $3$, and zero for $\beta J \le 1$, computed from the … | 0.115, 0.327, 0.809, 1.5 | to be filled at release |
| 8.3 | Subsets were computed at every size up to eight spins, and at ten spins for subsets of 1, 5 and 9 spins at $\beta J = 1.5$ and $3$. | 1.5 | to be filled at release |
| 8.3 | In every grain with $\beta J \ge 1.5$ the whole grain is admitted wherever its band opens, and no proper subset is admitted for its own share. | 1.5 | to be filled at release |
| 8.3 | The subsets are excluded by own return in 140 grid verdicts, where the rest of the grain holds a part's share by reacting to it, and by an empty band … | 140, 130 | to be filled at release |
| 8.3 | For $\beta J \in \{0.1, 0.5\}$ nothing is admitted, and with the coupling removed the gap degree is $\ln 2$ exactly and the band is empty until the … | 0.1, 0.5 | to be filled at release |
| 8.3 | The gap degree $d_k$ rises with size and coupling and tracks the barrier within a constant factor: the pooled slope of $d_k$ on $\beta\Delta F_N$ is … | 0.862, 10, 1.5 | to be filled at release |
| 8.3 | Where the finest admitted tolerance exceeds the scan's floor, it lies between 0.55 and 0.8 times $e^{-d_k}$ (Figure 4b), the relation of Remark 7. | 0.55, 0.8 | to be filled at release |
| 8.3 | The label-mode relaxation time matches the exact lumped magnetization chain to $1.6 \times 10^{-11}$ relative. | 1.6 \times 10^{-11} | to be filled at release |
| 8.3 | All subsets of a size are equivalent in an all-to-all grain, so the result tests composition by size alone, and the weakest split's interaction gap … | 2.00, 1.38 | to be filled at release |
| 8.3 | Figure 4: The grain. (**a**) Gap degree $d_k$ against the finite-size barrier $\beta\Delta F_N$ for every grain with … | (whole figure) | to be filled at release |
| 8.4 | It has four atoms: the free copy numbers of the two repressors U and V, truncated at 80, and the two promoter operators $O_U$ and $O_V$, each free or … | 80, 26,244 | to be filled at release |
| 8.4 | The stationary mass at the copy-number cap is $7.8 \times 10^{-9}$ in R1 and $6.5 \times 10^{-10}$ in R2. | 7.8 \times 10^{-9}, 6.5 \times 10^{-10} | to be filled at release |
| 8.4 | Of 140 scored verdicts, 122 agree (protein level 48 of 60, operator 74 of 80), and every disagreement has one cause: the expected region leaves out … | 140, 122, 48, 60, 74, 80 | to be filled at release |
| 8.4 | Among the computed regions the criterion selects the whole switch $\{U, V, O_U, O_V\}$ in R1 at every grid tolerance under $L_U$; in R1 at … | 0.05, 0.1, 0.2, 0.01, 0.02 | to be filled at release |
| 8.4 | Wherever the whole switch is selected, every proper sub-region containing the core fails own return, by 1.08 to about 10 nats. | 1.08, 10 | to be filled at release |
| 8.4 | The other exclusions are empty bands, including every region in R2 at $\varepsilon = 0.01$ to $0.1$, and the floor in one case. | 0.01, 0.1 | to be filled at release |
| 8.4 | Two propagators give the same verdicts at all 400 grid points and under the chain's mirror symmetry, and every deciding margin exceeds 246 times the … | 400, 246 | to be filled at release |
| 8.4 | Figure 5: The toggle switch. (**a**) The four atoms and their couplings. (**b**) Every computed region containing the … | (whole figure) | to be filled at release |
| 8.5 | The selections match the predictions in all 45 cells of labels, settings and grid tolerances, and no selected region holds both pairs; under the … | 45 | to be filled at release |
| 8.5 | The named fixed conditions match in 36 of 45 cells, and admission intervals in 8 of 9 cases (Appendix C). | 36, 45 | to be filled at release |
| 8.6 | The construction is a ferromagnetic triangle of spins beside an unrelated bit, which reads nothing and is read by nothing, flipping at rate $0.5$, … | 0.5, 0.01, 0.0005 | to be filled at release |
| 8.6 | With the bit fused into a part with one triangle spin, overlapping selected regions appear at $\varepsilon$ from 0.062 to 0.249 in the arm with the … | 0.062, 0.249 | to be filled at release |
| 8.6 | Figure 6: The triangle and the slowest bit at $\varepsilon = 0.1$. (**a**) The bit $z$ as its own part: the triangle is … | (whole figure) | to be filled at release |
| 8.7 | The chain has 48,600 states. | 48,600 | to be filled at release |
| 8.7 | Among all 64 regions containing B, the criterion selects $\{B, R, Y, \Sigma\}$ at $\varepsilon = 0.01$, $0.05$ and $0.1$, and no other region. | 64, 0.01, 0.05, 0.1 | `check regulator` |
| 8.7 | At $\varepsilon = 0.05$ its band is $[2.90, 28.16]$, placed by (a) with the disturbance and the integrity frozen, which are its fixed conditions; | 0.05, 2.90, 28.16 | `check regulator` |
| 8.7 | $\Delta_{\mathrm{law}} \le 0.0104$ against $\ln 1.05 = 0.049$, and the interaction gap is at least 3.21 nats. | 0.0104, 1.05, 0.049, 3.21 | to be filled at release |
| 8.7 | Every proper sub-region fails own return by more than 2.7 nats. | 2.7 | to be filled at release |
| 8.7 | The slow atoms stay outside by the band: in a region holding I or C, the integrity's wear or the regime's switching is a slow mode of the region's … | 1000, 61 | to be filled at release |
| 8.7 | The region $\{B, R, Y, \Sigma, W\}$ is excluded by interaction at $\varepsilon = 0.05$ and $0.1$, since cutting W from the rest loses nothing. | 0.05, 0.1 | `check regulator` |
| 8.7 | The criterion selects $\{B, R, Y\}$ at every $\varepsilon$, again uniquely among the 64 regions. | 64 | `check regulator` |
| 8.7 | The region holding Σ is admitted at $\varepsilon = 0.05$ and $0.1$ and is dropped by minimality. | 0.05, 0.1 | `check regulator` |
| 8.7 | The label does not need Σ's reaction: with Σ's moves averaged, neither value of $\{B, R, Y\}$'s label leaks faster by more than the tolerance allows … | 0.016, 1.05, 0.049, 0.05 | `check regulator` |
| 8.7 | The body in this variant is broken 0.63 of the time, against 0.19 in the regulator; the verdict tracks which variables the label needs, whatever … | 0.63, 0.19 | to be filled at release |
| 8.7 | The criterion selects $\{B, R, Y, \Sigma, \Sigma_2\}$ at $\varepsilon = 0.05$ and $0.1$, and the band is empty at 0.01. | 0.05, 0.1, 0.01 | `check two_setters` |
| 8.7 | Cutting either setter off raises the intact body's leak about 4.5-fold while the broken value's leak barely moves, so the interaction gap is at least … | 4.5, 1.48 | `check two_setters` |
| 8.7 | In the second, a plant X is held by two leaky integral controllers $U_1$ and $U_2$, and the criterion selects $\{X, U_1, U_2\}$ at $\varepsilon = … | 0.05, 0.1 | to be filled at release |
| 8.7 | Figure 7: The regulator. (**a**) The seven atoms and their couplings, with the selected region $\{B, R, Y, \Sigma\}$ … | (whole figure) | panel b's selections: `check regulator`; figure: to be filled at release |
| 8.8 | Table 5: Selection when a published rule sets the gain, among the nine regions formed from B with any of R, Y, Σ and … | (whole table) | to be filled at release |
| 8.8 | Every region holding the rule's variable has an empty band: its lower edge $t_0$, at least 314 time units and unbounded for Sage–Husa, lies above … | 314, 30 | to be filled at release |
| 8.8 | Where nothing is selected, {B, R, Y} fails by an empty band or, for the Eq. 17 rule, by own return; run blind to the readings, the Eq. 17 rule lets … | 0.05, 0.1 | to be filled at release |
| 8.8 | Every port holds the body worse than the self-record does (broken 0.66 to 0.78 of the time against 0.19), which bears on no verdict. | 0.66, 0.78, 0.19 | to be filled at release |
| 8.9 | A second engine, written from Appendix A's specification with only the chain definitions taken from the original code, recomputed 51 verdicts and … | 51 | to be filled at release |
| 9 | On this one designed model, with flow dependence read from the chain's half-rates, blankets register the difference between the regulator and its … | 94, 138 | to be filled at release |
| 9 | **Integrated information and exclusion.** Integrated information theory's exclusion postulate selects, among overlapping candidate systems with … | 4.0 | to be filled at release |
| 9 | A comparison on a shared case would need a discrete update grain and IIT 4.0's grain selection, and is left open. | 4.0 | to be filled at release |
| 10 | Two declared constants move reported verdicts: a floor of $\ln 10$ in place of $\ln 2$ removes the toggle switch's selection in its near-cusp regime … | 10, 0.2 | to be filled at release |
| 10 | The computed chains have up to 113,400 states, in the published-rule ports of Section 8.8, and up to ten parts. | 113,400 | to be filled at release |
| 11 | On textbook systems whose expected answers were read from their literatures before any chain was built, and scored once before the criterion was … | 88, 110 | to be filled at release |
| Appendix A | $t_L$ is the relaxation time of the highest-scoring mode, and $t_f$ is the longest relaxation time among the faster modes that differs from $t_L$ by … | 10 | to be filled at release |
| Appendix A | Spans are sampled at ratio $1 + \varepsilon$, capped at 400 per region, and the clauses are assumed to hold between samples as at their neighbors. | 400 | to be filled at release |
| Appendix A | Declared constants.** The balanced marginal $c_S$ (Definition 6); the floor's $\ln 2$ (Definition 9); the 400-span cap (A.7); the relative separation … | 400, 10 | to be filled at release |
| Appendix B | **Proof of Proposition 1.** If $Q$ is reversible, it is self-adjoint in $L^2(\pi)$, with eigenvalues $-\lambda_k \le 0$ and $\pi$-orthonormal … | 0 | to be filled at release |
| Appendix B | The set of spans at which $D_{\mathrm{cl}} \ge \ln(1/\varepsilon)$ is therefore an interval $(0, \tau_{\mathrm{hi}}]$, and the first crossing is the … | 0 | to be filled at release |
| Appendix B | On a finite chain $D_{\mathrm{cl}}$ is continuous in $\tau$, and $D_{\mathrm{cl}}(\tau) \to \infty$ as $\tau \to 0$. | 0 | to be filled at release |
| Appendix B | Own return holds because $\Delta_{\mathrm{law}} \equiv 0$; non-degeneracy and the floor hold by assumption; interaction is exempt for one part. | 0 | to be filled at release |
| Appendix B | At $\varepsilon = 1/2$ it reads $r > 2/3$, that is $\min_a \pi(A_a) > 0.4$. | 0.4 | to be filled at release |
| Appendix B | If $h$ is a part of a region, the cut law of the split $\{h\} \mid$ rest equals $Q$, since $h$ has no moves and no rate depends on its value as a … | 0 | to be filled at release |
| Appendix B | **Remark 1: ratios on the designed cases.** The ratio $\tau_{\mathrm{hi}}/(t_{\mathrm{exit}} \ln(1/(1-\varepsilon)))$ at $\varepsilon = 0.05$, with … | 0.05, 0.53, 2.00 | to be filled at release |
| Appendix B | Over the designed regions with $\varepsilon^*_R > 10^{-2}$, the smallest $\varepsilon$ at which $\tau_{\mathrm{hi}} \ge t_0$ lies between 0.46 and … | 10, 0.46, 0.84 | to be filled at release |
| Appendix B | The cut at $10^{-2}$ keeps the comparison above the scan's floor of 0.005; the two regions below the cut whose band's fine end lies inside the scan … | 10, 0.005, 0.64, 0.67 | to be filled at release |
| Appendix B | Freezing $p$ removes those flips, and averaging $p$ out of the region's rates removes the bias toward $g(p)$ that holds the label, so each of the two … | 10 | to be filled at release |
| Appendix B | Since $p$ carries the label, its laws given $L = 0$ and $L = 1$ differ in total variation by at least $1 - \varepsilon/\pi(A_0) - … | 0 | to be filled at release |
| Appendix B | **The floor's constant.** For $N$ independent two-state units, each flipping at rate $k$ each way, the generator's eigenvalues are $-2kj$, $j = 0, … | 0 | to be filled at release |
| Appendix B | **Why no clause on an information ratio follows from $\varepsilon$.** Fano's inequality for a binary label without tie states gives $H(L \mid … | 0.05, 0.714 | to be filled at release |
| Appendix C | The ball and the holder cases.** The ball's position $x \in \{0, \dots, 9\}$ moves to $x \pm 1$ at rate $\exp(-[U(x \pm 1) - U(x)]/(2T))$, reflecting … | 0, 0.5, 4.5, 2.5 | to be filled at release |
| Appendix C | A tilt $t \in \{0, 1\}$ adds $\pm h(x - 4.5)/4.5$ to $U$ and flips at rate $r$ in each direction, independently of the ball. | 0, 4.5 | to be filled at release |
| Appendix C | Cases: fixed bowl (a one-state bowl atom); strong tilt, $h = 3$, with $r = 10^{-6}$, $10^{-3}$, $30$ and $3000$; weak tilt, $h = 0.3$, $r = 10^{-6}$; … | 10, 30, 3000, 0.3 | to be filled at release |
| Appendix C | The atom in a trap uses $U(x) = 1.5\,(x - c_p)^2$ with the trap's center $c_p \in \{2, 7\}$ moving at rate $10^{-6}$ or $10^{-3}$, or fixed; its … | 1.5, 10 | to be filled at release |
| Appendix C | The flame's heat $\theta \in \{0, \dots, 9\}$ rises at rate $s\,u_\theta$ with $u = (0.2, 0.2, 0.2, 0.4, 1.0, 2.5, 2.5, 2.5, 2.5)$ and falls at rate … | 0, 0.2, 0.4, 1.0, 2.5 | to be filled at release |
| Appendix C | In the looped flame a supply atom $\sigma \in \{0, 1\}$ sets $s = 1$ or $0.8$, and switches to 1 at rate 0.5 while the flame is lit and to 0 at rate … | 0, 0.8, 0.5 | to be filled at release |
| Appendix C | Table C1 gives the verdicts at $\varepsilon = 0.05$ and across the grid, from a stable stationary solve. | 0.05 | to be filled at release |
| Appendix C | Table C1: Holder cases at $\varepsilon = 0.05$. | (whole table) | to be filled at release |
| Appendix C | The weak tilt is the named fixed condition at 0.01 to 0.05; at 0.1 and 0.2 the averaged law already reproduces the leak and no condition is named. | 0.01, 0.05, 0.1, 0.2 | to be filled at release |
| Appendix C | The *two-tilt ball* combines a weak tilt flipping at $10^{-6}$, which informs the well, with a strong tilt flipping at 30, which causes the exits. | 10, 30 | to be filled at release |
| Appendix C | It is the one computed case whose label places itself only with a frozen set: the unconditioned gate fails ($\mathrm{TV}_\emptyset = 0.2929$), every … | 0.2929, 4.6 \times 10^{-6} | to be filled at release |
| Appendix C | Verdicts at $\varepsilon = 0.05$, admission intervals and the knife-edge values of Table 2 are in the reproduction package with the chains. | 0.05 | to be filled at release |
| Appendix C | Textbook cases.** A continuous coordinate $z$ on $[-1.5, 1.5]$ becomes a grid of $n$ points, $z_i = -1.5 + h(i + \tfrac12)$, $h = 3/n$, with moves to … | 1.5, 40, 11 | to be filled at release |
| Appendix C | Static escape rates $\mu_- = 1.34 \times 10^{-2}$ and $\mu_+ = 1.65 \times 10^{-4}$. | 1.34 \times 10^{-2}, 1.65 \times 10^{-4} | to be filled at release |
| Appendix C | Regimes $\gamma = \mu_+/300$ (slow), $\sqrt{\mu_+\mu_-}$ and $\mu_-/4$ (intermediate), $100\mu_-$ (resonant) and $3000$ (average barrier). | 300, 100, 3000 | to be filled at release |
| Appendix C | The sources give an escape-time law; the verdict on the label is the reading. - *Hasselmann.* Slow variable $Y_s$, $n = 40$, $T = 1$, $U(y) = 5(y^2 - … | 40, 12.25, 8.33 \times 10^{-4} | to be filled at release |
| Appendix C | Expected: the slow variable's well is self-held. - *Slaving.* Driver $Z$, $n = 30$, $T = 0.25$, $U(z) = \Delta V (z^2 - 1)^2$, autonomous; follower … | 30, 0.25, 60 | to be filled at release |
| Appendix C | $\Delta V = 1$, $\kappa = 100$, $T_F = 4$, the driver flipping within the follower's label time. | 100 | to be filled at release |
| Appendix C | $\Delta V = 2.5$, $\kappa = 200$, $T_F = 14.58$, the follower's own excursions across zero far more frequent than the driver's flips. | 2.5, 200, 14.58 | to be filled at release |
| Appendix C | The toggle switch.** Repressor copy numbers $n_U, n_V \in \{0, \dots, 80\}$; operators $O_U, O_V$ free or bound. | 0, 80 | to be filled at release |
| Appendix C | A protein is born at rate $g = 40$ while its own operator is free, dies at rate $n$, and binds the opposing operator at rate $h\, n(n-1)/2$, which … | 40, 1000 | to be filled at release |
| Appendix C | $h = 125$ ($\alpha = 10$); | 125, 10 | to be filled at release |
| Appendix C | $h = 7.8125$ ($\alpha = 2.5$, near the cusp at $\alpha = 2$). | 7.8125, 2.5 | to be filled at release |
| Appendix C | $L_U$, $n_U$ above the mean-field saddle (8 in R1, 17 in R2); | 17 | to be filled at release |
| Appendix C | The third label, $n_U > n_V$, declares $\{U, V\}$ as one part, although $U$ and $V$ are coupled only through the operators, a declaration Definition … | 20, 130, 160 | to be filled at release |
| Appendix C | Two objects in a bowl.** Ball constituents $b_1, b_2$ and bowl constituents $w_1, w_2$ on rings of five sites, each pair bound when its members are … | 10, 0.5, 4.5 | to be filled at release |
| Appendix C | Settings: tilt constant ($h = 1$); tilt flipping at $10^{-7}$ ($h = 1$); tilt flipping at $2 \times 10^{-4}$ with $h = 10$. | 10, 2 \times 10^{-4} | to be filled at release |
| Appendix C | The grain.** $N$ spins under Glauber dynamics with one flip attempt per spin per unit time, energy $-(J/N)\sum_{i<j}\sigma_i\sigma_j$, $\beta = 1$; … | 0 | to be filled at release |
| Appendix C | $J = 0$ at the same temperature and a gauge copy of the $\beta J = 3$ grain whose ordered states have zero magnetization. | 0 | to be filled at release |
| Appendix C | Disjointness constructions.** A ferromagnetic triangle ($J = 1$, $T = 0.6$, Glauber) beside a bit that flips at rate $r_E \in \{0.5, 0.01, 0.0005\}$ … | 0.6, 0.5, 0.01, 0.0005, 2.2, 30, 200 | to be filled at release |
| Appendix D | Eigenvector-based stationary solves and double-precision exponentiation are unreliable on the stiff holder chains, whose rates span from $10^{-6}$ to … | 10, 5 \times 10^8 | to be filled at release |
| Appendix D | Table D1: Accuracy by family. | (whole table) | to be filled at release |
| Appendix D | For the holder cases, dense Padé exponentiation is not one of the two propagators: on the slowly flipping tilt and the moving traps, at spans above … | 10, 30 | to be filled at release |
| Appendix D | The 80- and 120-digit computations agree at every band top to the last printed digit, and a second engine written independently (40-digit … | 80, 120, 40 | to be filled at release |
| Appendix D | Closure curves.** On 93 stored closure curves (textbook, toggle, two objects, regulator, holder and designed cases, with both propagators where … | 93, 10, 0.01, 0.02, 0.05, 0.1, 0.2 | to be filled at release |
| Appendix D | Table D2: Ratio of projected to full-chain exit time. | (whole table) | to be filled at release |
| Appendix D | *Lower edge from the full chain.* Replacing $t_0(S)$ by $\max_a 1/(\lambda_2^a - \lambda_1^a)$ of the full chain killed on leaving $A_a$, with every … | 1.7 \times 10^4, 9.7 \times 10^3, 300, 23 | to be filled at release |
| Appendix D | Computed within each slice of the frozen parents W, C and I, it still empties the band at $\varepsilon = 0.01$ and $0.05$, and at $0.1$ it leaves the … | 0.01, 0.05, 0.1, 22.2, 60.3 | to be filled at release |
| Appendix D | Declared constants and truncation.** *Floor.* Recomputed from the stored gap degrees, a floor of $\ln 4$ in place of $\ln 2$ removes two admissions, … | 0.2 | to be filled at release |
| Appendix D | A floor of $\ln 10$ removes 17 coarse-tolerance admissions of grains with $\beta J \le 2$ and $N \le 10$, the toggle switch's selection in R2 at 0.2, … | 10, 17, 0.2 | to be filled at release |
| Appendix D | *Span cap.* On the holder and designed cases at the grid tolerances (137 evaluations, 12 of which the cap of 400 binds), caps of 200 and 800 change … | 137, 12, 400, 200, 800 | to be filled at release |
| Appendix D | *Copy-number cap.* The toggle switch's stationary mass at the cap of 80 copies is $7.8 \times 10^{-9}$ in R1 and $6.5 \times 10^{-10}$ in R2, and the … | 80, 7.8 \times 10^{-9}, 6.5 \times 10^{-10}, 70, 9.9 \times 10^{-6}, 9.6 \times 10^{-7} | to be filled at release |
| Appendix D | On the holder and designed cases it recomputed 51 verdicts and values, changed no admission and no selection, and agrees with every value reported … | 51 | to be filled at release |
| Appendix D | Software and deposit.** Python 3.13 with NumPy 2.5.3, SciPy 1.18.1 and mpmath 1.4.1; | 3.13, 2.5, 1.18, 1.4 | to be filled at release |
| Appendix E | The chain.** Seven atoms: the body's strain $x$ on nine points of spacing 0.75 on $[-3, 3]$ plus one broken state (B); the disturbance $w$ and the … | 0.75, 0, 1.5, 48,600 | to be filled at release |
| Appendix E | Regime 0 is noisy and slow (disturbance step 0.002, relaxation 0.001, reading-noise variance 20), regime 1 clear and fast (1, 0.5, 0.02); | 0, 0.002, 0.001, 20, 0.5, 0.02 | to be filled at release |
| Appendix E | C switches at $k_C = 5 \times 10^{-4}$ each way. | 5 \times 10^{-4} | to be filled at release |
| Appendix E | The body relaxes at $g = 50$ with jitter $0.005$, breaks when the strain leaves $[-3, 3]$, and is rebuilt at $r_b = 2 \times 10^{-3}$. | 50, 0.005, 2 \times 10^{-3} | to be filled at release |
| Appendix E | While B is intact R drifts at $K y$, with $K$ the gain Σ sets; while B is broken R relaxes to 0 at rate 1. | 0 | to be filled at release |
| Appendix E | Y refreshes at rate 200 to a draw of the strain plus reading noise, rounded to its grid. Σ moves only jointly with a refresh $y \to y'$ and only … | 200, 2.25, 0.1, 7.07, 0.01 | to be filled at release |
| Appendix E | The integrity wears at $\delta = 10^{-3}$ and is repaired at 0.05 while B is intact and $x = 0$. | 10, 0.05, 0 | to be filled at release |
| Appendix E | The label is $L = 1$ when B is broken, with stationary mass 0.194, so the label is degenerate at $\varepsilon = 0.2$ and the grid is 0.01, 0.05, 0.1. | 0.194, 0.2, 0.01, 0.05, 0.1 | to be filled at release |
| Appendix E | The band tops are $\tau_{\mathrm{hi}} = 5.20$, $28.16$ and $60.26$. | 5.20, 28.16, 60.26 | `check regulator` |
| Appendix E | *Variants.* The *error-size variant* differs only in Σ's rise rule, $\|y'\| > 2.25$: it rises on a large reading, and its gains, gate and rates are … | 2.25, 0.628, 3.05, 16.34, 34.91 | to be filled at release |
| Appendix E | In the *oracle variant* Y refreshes alone, and Σ rises at $200\,\bar p_C$ and falls at $0.1 \times 200\,(1 - \bar p_C)$, gated by I, with $\bar p_C = … | 200, 0.1, 0.531, 1.91 \times 10^{-4}, 0.368, 5.17, 27.99, 60.86 | to be filled at release |
| Appendix E | The selected region.** $\{B, R, Y, \Sigma\}$ has $t_0 = 2.902$ and gap degree $d_k = 4.93$. | 2.902, 4.93 | `check regulator` (t0) |
| Appendix E | Its bands are $[2.902, 5.201]$ at $\varepsilon = 0.01$, placed by (a) with W, C and I frozen; | 2.902, 5.201, 0.01 | `check regulator` (placements and frozen parents) |
| Appendix E | $[2.902, 28.158]$ at 0.05, with W and I frozen; and $[2.902, 60.264]$ at 0.1, with W frozen. | 2.902, 28.158, 0.05, 60.264, 0.1 | to be filled at release |
| Appendix E | $\Delta_{\mathrm{law}}$ is at most 0.0007, 0.0104 and 0.0287 nats, the interaction gap at least 3.56, 3.21 and 2.80, and the propagators' largest … | 0.0007, 0.0104, 0.0287, 3.56, 3.21, 2.80, 1.3 \times 10^{-9} | `check regulator` (Delta_law and interaction gap) |
| Appendix E | In the error-size variant $\{B, R, Y\}$ has $\Delta_{\mathrm{law}}$ at most 0.0025, 0.016 and 0.038. | 0.0025, 0.016, 0.038 | `check regulator` |
| Appendix E | A diagnostic locates $\{B, R, Y\}$'s own-return failure: restoring I's reaction in its replaced law leaves that law's leak unchanged (closure … | 3.214, 3.215, 5.2, 0.029, 60 | to be filled at release |
| Appendix E | In a world with the clear regime only, Σ sits at level 0 and barely reacts, and $\{B, R, Y\}$ is selected at $\varepsilon = 0.01$ (band $[1.000, … | 0, 0.01, 1.000, 5.031, 0.043 | to be filled at release |
| Appendix E | Every region containing B.** Of the 64 regions, the 48 holding I or C are excluded in every variant at every $\varepsilon$ by $\tau_{\mathrm{hi}} < … | 64, 48 | `check regulator` |
| Appendix E | Three of them per variant, with 24,300 or 48,600 states, were not computed; the bound below decides them, and each contains the variant's selection, … | 24,300, 48,600 | `check regulator` |
| Appendix E | Table E1 gives the other 16. | 16 | `check regulator` |
| Appendix E | Hence $t_0 \ge 1/\delta = 1000$ for every region holding I and $t_0 \ge 1/(2k_C) = 1000$ for every region holding C, above every $\tau_{\mathrm{hi}}$ … | 1000 | to be filled at release |
| Appendix E | Table E1: Regions containing B and neither I nor C, by variant, at $\varepsilon = 0.01 / 0.05 / 0.1$. OR, own return … | (whole table) | `check regulator` (every entry, from stored outputs; a subset recomputed) |
| Appendix E | A region adding W to a region without C has the same replaced law, because W's rates depend only on W and C and the only atom whose rates depend on W … | 8 \times 10^{-16} | to be filled at release |
| Appendix E | Such a region therefore fails own return wherever its D-free part does at the band's top; at $\varepsilon = 0.01$ it is excluded by an empty band … | 0.01, 4.4, 8.6, 5.2 | to be filled at release |
| Appendix E | In the error-size variant at $\varepsilon = 0.05$, $\{B, R, Y, \Sigma, W\}$ passes interaction by 0.0025 nats (gap 0.0513 against 0.0488) and is … | 0.05, 0.0025, 0.0513, 0.0488 | `check regulator` |
| Appendix E | $\{B, R, Y, W\}$ fails it by 0.0095. | 0.0095 | to be filled at release |
| Appendix E | In the regulator, $\pi_S$ puts weight 0.81 on intact states where $c_S$ puts 0.5. | 0.81, 0.5 | to be filled at release |
| Appendix E | In the regulator, $\{B, R, Y\}$ fails own return under $\pi_S$ with $\Delta_{\mathrm{law}}$ from 0.27 to 1.20 nats; | 0.27, 1.20 | to be filled at release |
| Appendix E | $\{B, R, Y, \Sigma\}$ passes with $\Delta_{\mathrm{law}}$ at most 0.0013, 0.0181 and 0.0454, so its own-return margin shrinks from 0.0093 to 0.0087 … | 0.0013, 0.0181, 0.0454, 0.0093, 0.0087, 0.01, 0.0666, 0.0500, 0.1 | to be filled at release |
| Appendix E | In the error-size variant, $\{B, R, Y\}$ passes with $\Delta_{\mathrm{law}}$ from $-0.52$ to $-0.49$, and $\{B, R, Y, \Sigma\}$ is admitted at 0.05 … | 0.52, 0.49, 0.05, 0.1 | to be filled at release |
| Appendix E | Under T1 the regulator admits 94 partitions and the error-size variant 138, the regulator's a subset; the 44 partitions admissible only for the … | 94, 138, 44 | to be filled at release |
| Appendix E | Under T2 both admit the same 82 partitions, under T3 the same 38. | 82, 38 | to be filled at release |
| Appendix E | The stationary condition, the conditional mutual information of internal and external atoms given the blanket, is at most 0.003 nats in the regulator … | 0.003, 0.009 | to be filled at release |
| Appendix E | Published learning rules.** Each rule replaces Σ's rule and keeps Σ's place: its state moves jointly with Y's refreshes, gated by I, on 7 to 9 levels … | 0.01, 7.07 | to be filled at release |
| Appendix E | The filter's port fails at 7 and 9 levels, because rounding its mean onto levels 1.64 nats apart drags its gain below the rule's; finer levels exceed … | 1.64 | to be filled at release |
| Appendix E | Table E2: The nine evaluated regions under each published rule, at $\varepsilon = 0.01 / 0.05 / 0.1$; abbreviations as … | (whole table) | to be filled at release |
