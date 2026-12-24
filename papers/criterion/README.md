# A Dynamical Criterion for Individuation in Markov Chains

Every number, table and figure of the criterion paper comes from the package `bmcrit` and the stored run outputs in
`outputs/`. These checks reproduce them:

```
python papers/criterion/reproduce.py              # every check below (about 50 minutes on one core)
python papers/criterion/reproduce.py --quick      # smaller recomputations (a few minutes)
python -m bmcrit.check holders                    # one check
```

| Check | Paper | Recomputed from the code | Read from the stored outputs |
|---|---|---|---|
| `textbook` | Section 8.2, Table 4, Figure 3a | the barrier and Hasselmann chains propagated and evaluated; the slaving chains evaluated from their stored propagations, with one direct propagation | the agreement scoring inputs |
| `holders` | Sections 3 to 7, Table C1, Figure 2 | all thirteen holder cases in 80-digit arithmetic, with Figure 2's curves and the 120-digit check (quick: four cases) | the flame's per-value own-return loss |
| `designed` | Section 5.3, Table 2, Figure 3b | every designed row with its admission interval | — |
| `grain` | Section 8.3, Figure 4 | five arms (quick: one) | the pooled slope, tolerances, subsets and gaps over all arms |
| `toggle` | Section 8.4, Figure 5, Appendices C.4 and D.4 | three regions' statistics; both regimes' stationary laws and the mass at the cap | the scoring, selections and own-return margins |
| `two_objects` | Section 8.5 | every case's verdicts from the stored propagations; two fresh propagations | the scoring against the predictions |
| `disjointness` | Section 8.6, Figure 6 | the free spins under every declaration; the slowest-bit triangle at the grid tolerances | the selections and overlaps over all arms |
| `regulator` | Section 8.7, Appendix E, Table E1, Figure 7 | two regions and every region holding I or C up to 1,500 projected states | the selection among all 64 regions in three variants; Table E1 |
| `two_setters` | Section 8.7 (two self-records) | the two working laws behind the failing candidate; direction for every candidate; four regions | the selection |
| `redundancy` | Section 8.7 (two integral controllers) | two regions (quick: one) | the selections and own-return failures |
| `ports` | Section 8.8, Table 5, Appendix E.6, Table E2 | one region | the selections, time broken and empty bands under every rule |
| `clauses` | Section 10 (one clause removed at a time) | eight rows (full: every row but the toggle's, the regulator's and eight of the two objects') | the selections of all 41 rows with each clause removed |
| `settling` | Sections 8.7 and 10 (measured settling) | three regions (full: every region but six of large chains and the toggle switch's two-value arrays; `BMCRIT_FULL=1` adds the six) | the settling measures of every region and the selections read with them |
| `pcca` | Section 9 (PCCA+ splits) | the splits of the tilted ball and one slaving chain (full: both slaving chains and the criterion on the ball's split) | the selections of the slaving chains |
| `port_clocks` | Sections 1 and 8.8 (clocks sped up) | the control arm at 256 (full: a memory arm, one of its regions and the arm with the largest rates) | lower edges, band tops and regions of every arm |
| `blankets` | Section 9, Appendix E.5 | the partitions and conditional informations of the regulator and its error-size variant (quick: the regulator) | — |
| `numerics` | Section 3.2, Appendix D | the floor sensitivity and the statistics of every closure curve, with the holder and designed curves and the designed ratios from their chains (quick: from the stored outputs only) | Table D2, the lower-edge controls, the span cap and the second engine's counts |
| `figures` | Figures 1 to 7 | every figure redrawn; its plotted content (coordinates, limits, text) compared with the published figure's, and its pixels with the published image | — |

Each check prints every claim with its place in the paper, the reproduced value, the paper's value and PASS, FAIL or
DIFF (a known difference, explained in the output).

## Every number, table and figure

One row per sentence that states a number, and one per table and figure, in the order of the manuscript. Values
leave out section numbers, cross-references and citation years. The columns:

- **Reproduced by**: `check X` is `python -m bmcrit.check X`; "declared in" names the code that sets a model or method
  parameter; "no computation" marks a definition, a mathematical statement or a description; "the cited source" marks a
  value taken from the literature.
- **Output**: the stored output that holds the value.
- **Asserted**: whether the check compares the row's values with the paper (yes, partly or no). A row marked "no"
  has its values in the named output, and the check does not compare them with the printed text yet.

Rows marked "to be filled at release" have no stored output in this repository yet: the grid refinement of the
textbook chains (Section 8.2) and the lower edge computed within each slice of the regulator's frozen parents
(Appendix D.3).

| Location | Statement | Values | Reproduced by | Output | Asserted |
|---|---|---|---|---|---|
| Abstract | When the label's two values leak equally, interaction removes two-part regions whose cut randomizes the label above ε ≈ 0.366. | 0.366 | `check textbook` | `outputs/criterion/textbook/` | yes |
| 1 | When the label's two values leak equally, it removes a two-part region whose cut law turns the label into a coin flip once ε exceeds (√3 - 1)/2 ≈ 0.366. | 0.366 | `check textbook` | `outputs/criterion/textbook/` | yes |
| 1 | On three textbook systems whose expected answers were read from their literatures before any chain was built, and scored once before the criterion was fixed, the … | 88, 110, 20, 22 | `check textbook` | `outputs/criterion/textbook/` | partly |
| 1 | When published learning rules set the regulator's gain, their variables lie outside every selected region: … and for the three rules tested, speeding the variable's clock up to 256 times does not bring it inside (Section 8.8). | 256 | `check ports`, `check port_clocks` | `outputs/criterion/ports/`, `outputs/criterion/port-clocks/` | yes |
| 2.2 | The atoms are the ball's position x on ten sites spanning a double well of barrier 5 at temperature 0.5, and a tilt t with two values, each favoring one well, that flips … | 0.5 | declared in `src/bmcrit/dense/holders.py` | — | — |
| 2.5 | **Figure 1.** The three modifications on a schematic chain with a two-atom region and a three-atom environment. (a) The chain's law. … | (figure) | `check figures` | `outputs/figures/criterion/fig1_modifications.png` | redrawn, same content |
| 2.5 | **Table 1.** The criterion at a glance. Thresholds are given with the reading of ε they use (Definition 5). | (table) | no computation | — | — |
| 2.6 | The criterion has four declared choices: the balanced marginal c_S, the floor's constant ln 2 (Section 3), a cap of 400 sampled spans per region, and a relative … | 400, 10⁻³ | declared in `src/bmcrit/region.py` | — | — |
| 3 | For the ball in the fixed bowl at ε = 0.05, the ball settles inside a well within about 0.13 time units and still shows its starting well with probability 0.95 at span … | 0.05, 0.13, 0.95, 622.8, 1.1 × 10⁴, 0.128 | `check holders` | `outputs/criterion/holders/records.json` | partly |
| 3.1 | Several chains of Section 8 are non-reversible; on every stored closure curve D_cl rises nowhere by more than 10⁻⁶ relative and crosses each grid level at most once … | 10⁻⁶ | `check numerics` | `outputs/criterion/numerics/` | yes |
| 3.2 | The candidate spans are Γ^0_ε(S) = τ_hi (1+ε)^-i : i = 0, …, n t_0, n = ln(τ_hi/t_0) / ln(1+ε) , at most 400 points, spaced geometrically when capped; the set is empty … | 400 | declared in `src/bmcrit/region.py` | — | — |
| 3.2 | Early fast leaks from the restricted ensemble pull the ratio below 1 and counted returns push it above; on the designed cases it lies between 0.53 and 2.00 at ε = 0.05 … | 0.53, 2.00, 0.05 | `check numerics` | `outputs/criterion/numerics/` | yes |
| 3.2 | Neither remark enters a verdict, and the assumption behind them can fail: the ratio of projected to full-chain exit times runs from 0.024 to 1.67 across the computed … | 0.024, 1.67 | `check numerics` | `outputs/criterion/numerics/qsd_compare.jsonl` | yes |
| 3.2 | Taken from the full killed chain, the lower edge would follow the environment's slowest motion: on the ball under a slowly flipping tilt it rises to about 10⁴ and every … | 10⁴, 300 | `check numerics` | `outputs/criterion/numerics/t0_control_ball.json` | partly |
| 3.3 | In the region's projected chain, t_L is the relaxation time of the mode whose eigenfunction has the largest π_S-weighted correlation with the indicator 1_A_1 of the … | 10⁻³ | declared in `src/bmcrit/region.py` | — | — |
| 4.3 | The statement is an argument, unquantified (Appendix B); every computed instance has an empty band, with TV_∅ from 0.496 to 1.000 (Appendix C). | 0.496, 1.000 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 4.4 | Figure 2 shows the ball's well in four bowls at ε = 0.05. | 0.05 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 4.4 | Every drive law equals the chain's law, and the band is [0.128, 622.8]. | 0.128, 622.8 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 4.4 | (b) A strong tilt flipping at rate 10⁻⁶. | 10⁻⁶ | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 4.4 | Up to τ_hi ≈ 5.0 × 10⁴ the tilt flips with probability near ε, so its flips are the label's exits, and it picks the well (TV_∅ = 0.996). | 5.0 × 10⁴, 0.996 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 4.4 | The frozen law misses the leak at the top by 2.75 nats, the averaged law by -2.30, and the gate fails: the band is empty (Remark 4). | 2.75, 2.30 | `check holders` | `outputs/criterion/holders/records.json` | no |
| 4.4 | (c) A strong tilt that flips faster than the ball hops, at rate 30. | 30 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 4.4 | It picks neither well (TV_∅ = 4 × 10⁻⁶), and neither limit reproduces the leak (misses of 0.42 and -1.56 nats at the top). | 4 × 10⁻⁶, 0.42, 1.56 | `check holders` | `outputs/criterion/holders/records.json` | partly |
| 4.4 | The leak rate is constant from span 24.6 to the top, so the label places itself, and the band is [24.59, 326.5]: the tilt modulates the barrier faster than the ball … | 24.6, 24.59, 326.5 | `check holders` | `outputs/criterion/holders/records.json` | partly |
| 4.4 | The tilt informs the well (TV_∅ = 0.316) and does not move over the band; freezing it reproduces the leak (gap 8 × 10⁻⁵ nats at the top), the band is [0.126, 661.3], and … | 0.316, 8 × 10⁻⁵, 0.126, 661.3 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 4.4 | **Figure 2.** The ball's closure exponent D_cl(τ) at ε = 0.05 with the frozen-drive, averaged-drive and replaced-law curves; the … | (figure) | `check figures`, `check holders` | `outputs/figures/criterion/fig2_ball.png` | redrawn, same content |
| 5.1 | The supply barely distinguishes lit from unlit (TV_∅ = 0.0053) and the leak rate is constant near the top, so the flame has a (b) band, [3.06, 8.52] at ε = 0.05. | 3.06, 8.52, 0.05 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 5.1 | Own return excludes it: with the supply's reaction removed the flame leaks faster, and Δ_law runs from 0.057 to 0.320 against ln 1.05 = 0.0488. | 0.057, 0.320, 1.05, 0.0488 | `check holders` | `outputs/criterion/holders/records.json` | partly |
| 5.1 | With the supply held fixed the flame is admitted at ε = 0.02, 0.05 and 0.1. | 0.02, 0.05, 0.1 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 5.3 | Table 2 gives three designed cases; their computed admission intervals on the scan [0.005, 0.499) equal the intervals the proposition predicts. | 0.005, 0.499 | `check designed` | `outputs/criterion/designed/rows.json` | — |
| 5.3 | **Table 2.** Followers of a frozen driver (designed cases). | (table) | `check designed` | `outputs/criterion/designed/rows.json` | every entry |
| 5.3 | The computed ratios, 0.60, 0.97 and 1.04, are of order one; the last lies just above what the picture gives. | 0.60, 0.97, 1.04 | `check designed` | `outputs/criterion/designed/rows.json` | yes |
| 6.1 | If the two values leak equally there, δ(τ_hi) = ln(1/ε) - ln 2, and S fails interaction at every ε in ((√3 - 1)/2,\ 1/2) at which the hypothesis holds, with (√3 - 1)/2 ≈ … | 0.366 | no computation | — | — |
| 6.1 | For a label without tie states, flux balance (Section 2.4) gives min_a _a = rε, with r the ratio of the smaller mass to the larger; the ceiling is then the root of … | 0.4 | no computation | — | — |
| 6.1 | The slaving label of Section 8.2 is symmetric, so its two values leak equally, and the ceiling removed this pair above ε = 0.366 in both regimes. | 0.366 | `check textbook` | `outputs/criterion/textbook/` | yes |
| 7 | For the ball under the weak, slowly flipping tilt it is 0.059 > ln 1.05 at τ_hi, although the tilt does not pick the well (P_e = 0.342): averaging removes a condition … | 0.059, 1.05, 0.342 | `check holders` | `outputs/criterion/holders/records.json` | partly |
| 7 | The place of an atom in a fixed trap is a degenerate label; when the trap's place is a variable that predicts the atom's, the copy test excludes the label, and when the … | 10⁻³, 10⁻⁶ | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 7 | TV_∅ = 1.000). | 1.000 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 7 | A bound pair holds its binding internally: two particles on a ring of eight sites are bound when adjacent, the label reads both, and the pair is admitted at ε = 0.05, … | 0.05, 0.1, 0.2 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| 8.1 | **Table 3.** The case families and what each can show. | (table) | no computation | — | — |
| 8.2 | On three textbook systems the criterion agrees with 88 of 110 scored verdicts. | 88, 110 | `check textbook` | `outputs/criterion/textbook/` | yes |
| 8.2 | Twenty of the 22 disagreements are the two intermediate regimes of a fluctuating barrier, where it agrees with none; without those regimes it agrees with 88 of 90. | 22, 88, 90 | `check textbook` | `outputs/criterion/textbook/` | partly |
| 8.2 | Each scored region's admission and each case's selection at the five grid tolerances give 110 scored verdicts (Table 4). | 110 | `check textbook` | `outputs/criterion/textbook/` | yes |
| 8.2 | **Table 4.** Textbook cases: admission on the grid ε ∈ 0.01, 0.02, 0.05, 0.1, 0.2, admission interval on [0.005, 0.499), and … | (table) | `check textbook` | `outputs/criterion/textbook/` | every entry |
| 8.2 | Intermediate barrier, 20 verdicts. | 20 | `check textbook` | `outputs/criterion/textbook/` | no |
| 8.2 | The criterion admits and selects the particle's well at every tolerance, placed by (a) with the barrier frozen: the frozen law matches the leak at the band's top to … | 0.018, 0.036 | `check textbook` | `outputs/criterion/textbook/` | no |
| 8.2 | The band's top lies at 0.003 to 0.17 of the label's exit time, and over the band the barrier switches on average at most about 0.2 times. | 0.003, 0.17, 0.2 | `check textbook` | `outputs/criterion/textbook/` | no |
| 8.2 | Slaving at ε = 0.01, 2 verdicts. | 0.01 | `check textbook` | `outputs/criterion/textbook/` | yes |
| 8.2 | The follower with its driver is admitted (τ_hi = 0.270 ≥ t_0 = 0.133), where the expected answers' rule, which puts the lower edge at the label window's fast time t_f = … | 0.270, 0.133, 0.302 | `check textbook` | `outputs/criterion/textbook/` | no |
| 8.2 | The follower with its driver loses admission above ε = 0.366 in both slaving regimes, as Proposition 5 requires; the expected answers keep it. | 0.366 | `check textbook` | `outputs/criterion/textbook/` | yes |
| 8.2 | The follower alone has an empty band at every tolerance: the driver's flips are its exits, and the driver distinguishes its values (TV_∅ ≥ 0.992; | 0.992 | `check textbook` | `outputs/criterion/textbook/` | no |
| 8.2 | The slow variable is admitted with the weather outside, its label placing itself: the weather causes the escapes without distinguishing the wells (TV_∅ = 0.0006), and … | 0.44, 0.96 | `check textbook` | `outputs/criterion/textbook/` | no |
| 8.2 | Halving the grid spacing of every continuous coordinate changes no verdict and no selection in the 100 grid verdicts compared; admission-interval ends move by at most … | 100, 0.0009 | to be filled at release | — | — |
| 8.2 | Two resolutions give no convergence order, and the slow variable's spans move by up to 36%, so they are not converged values, although its verdicts hold. | 36 | to be filled at release | — | — |
| 8.2 | **Figure 3.** The output: one bar per region over ε from 0.005 to 0.5, filled where admitted, with selections marked at grid … | (figure) | `check figures`, `check textbook` | `outputs/figures/criterion/fig3_ranges.png` | redrawn, same content |
| 8.3 | The grains are Curie–Weiss spins under Glauber dynamics, N = 2 to 10, β J ∈ 0.1, 0.5, 1, 1.5, 2, 3, each spin its own part, with the magnetization's sign as the label … | 10, 0.1, 0.5, 1.5 | declared in `src/bmcrit/grain/grain.py` | — | — |
| 8.3 | The mean-field barrier per spin is 0.115, 0.327 and 0.809 at β J = 1.5, 2 and 3, and zero for β J ≤ 1, computed from the Curie–Weiss free energy [35]; at these sizes … | 0.115, 0.327, 0.809, 1.5 | `check grain` | `outputs/criterion/grain/` | yes |
| 8.3 | Subsets were computed at every size up to eight spins, and at ten spins for subsets of 1, 5 and 9 spins at β J = 1.5 and 3. | 1.5 | `check grain` | `outputs/criterion/grain/` | yes |
| 8.3 | In every grain with β J ≥ 1.5 the whole grain is admitted wherever its band opens, and no proper subset is admitted for its own share. | 1.5 | `check grain` | `outputs/criterion/grain/` | yes |
| 8.3 | The subsets are excluded by own return in 140 grid verdicts, where the rest of the grain holds a part's share by reacting to it, and by an empty band in the other 130. | 140, 130 | `check grain` | `outputs/criterion/grain/` | yes |
| 8.3 | For β J ∈ 0.1, 0.5 nothing is admitted, and with the coupling removed the gap degree is ln 2 exactly and the band is empty until the label turns degenerate. | 0.1, 0.5 | `check grain` | `outputs/criterion/grain/` | yes |
| 8.3 | The gap degree d_k rises with size and coupling and tracks the barrier within a constant factor: the pooled slope of d_k on βΔ F_N is 0.862 over N = 4 to 10 and β J ∈ … | 0.862, 10, 1.5 | `check grain` | `outputs/criterion/grain/` | yes |
| 8.3 | Where the finest admitted tolerance exceeds the scan's floor, it lies between 0.54 and 0.78 times e^-d_k (Figure 4b), the relation of Remark 7. | 0.54, 0.78 | `check grain` | `outputs/criterion/grain/` | yes |
| 8.3 | The label-mode relaxation time matches the exact lumped magnetization chain to 1.6 × 10⁻¹¹ relative. | 1.6 × 10⁻¹¹ | `check grain` | `outputs/criterion/grain/` | yes |
| 8.3 | All subsets of a size are equivalent in an all-to-all grain, so the result tests composition by size alone, and the weakest split's interaction gap at the band's lower … | 2.00, 1.38 | `check grain` | `outputs/criterion/grain/` | yes |
| 8.3 | **Figure 4.** The grain. (a) Gap degree d_k against the finite-size barrier βΔ F_N for every grain with β J ≥ 1.5; color is the … | (figure) | `check figures`, `check grain` | `outputs/figures/criterion/fig4_grain.png` | redrawn, same content |
| 8.4 | It has four atoms: the free copy numbers of the two repressors U and V, truncated at 80, and the two promoter operators O_U and O_V, each free or bound by a pair of the … | 80, 26,244 | declared in `src/bmcrit/toggle/chain.py` | — | — |
| 8.4 | The stationary mass at the copy-number cap is 7.8 × 10⁻⁹ in R1 and 6.5 × 10⁻¹⁰ in R2. | 7.8 × 10⁻⁹, 6.5 × 10⁻¹⁰ | `check toggle` | `outputs/criterion/toggle/` | yes |
| 8.4 | Of 140 scored verdicts, 122 agree (protein level 48 of 60, operator 74 of 80), and every disagreement has one cause: the expected region leaves out one or both operators … | 140, 122, 48, 60, 74, 80 | `check toggle` | `outputs/criterion/toggle/` | yes |
| 8.4 | Among the computed regions the criterion selects the whole switch U, V, O_U, O_V in R1 at every grid tolerance under L_U; in R1 at ε = 0.05, 0.1 and 0.2 under L_O, with … | 0.05, 0.1, 0.2, 0.01, 0.02 | `check toggle` | `outputs/criterion/toggle/` | yes |
| 8.4 | Wherever the whole switch is selected, every proper sub-region containing the core is excluded, by own return in all but two cases, with margins from 1.08 to about 10 … | 1.08, 10 | `check toggle` | `outputs/criterion/toggle/` | yes |
| 8.4 | The two cases are O_U, V and O_U, V, O_V under L_O in R1 at ε = 0.05 and 0.1, whose bands are empty. | 0.05, 0.1 | `check toggle` | `outputs/criterion/toggle/` | yes |
| 8.4 | The other exclusions are empty bands, including every region in R2 at ε = 0.01 to 0.1, and the floor in one case. | 0.01, 0.1 | `check toggle` | `outputs/criterion/toggle/` | yes |
| 8.4 | Two propagators give the same verdicts at all 400 grid points and under the chain's mirror symmetry, and every deciding margin exceeds 246 times the propagators' … | 400, 246 | `check toggle` | `outputs/criterion/toggle/` | no |
| 8.4 | **Figure 5.** The toggle switch. (a) The four atoms and their couplings. (b) Every computed region containing the core, under L_U and … | (figure) | `check figures`, `check toggle` | `outputs/figures/criterion/fig5_toggle.png` | redrawn, same content |
| 8.5 | The selections match the predictions in all 45 cells of labels, settings and grid tolerances, and no selected region holds both pairs; under the moving tilt the ball's … | 45 | `check two_objects` | `outputs/criterion/two-objects/` | yes |
| 8.5 | The named fixed conditions match in 36 of 45 cells, and admission intervals in 8 of 9 cases (Appendix C). | 36, 45 | `check two_objects` | `outputs/criterion/two-objects/` | yes |
| 8.6 | The construction is a ferromagnetic triangle of spins beside an unrelated bit, which reads nothing and is read by nothing, flipping at rate 0.5, 0.01 or 0.0005. | 0.5, 0.01, 0.0005 | declared in `src/bmcrit/disjoint/run.py` | — | — |
| 8.6 | With the bit fused into a part with one triangle spin, overlapping selected regions appear at ε from 0.062 to 0.249 in the arm with the slowest bit: the fused part … | 0.062, 0.249 | `check disjointness` | `outputs/criterion/disjointness/` | yes |
| 8.6 | **Figure 6.** The triangle and the slowest bit at ε = 0.1. (a) The bit z as its own part: the triangle is the only selected region. … | (figure) | `check figures`, `check disjointness` | `outputs/figures/criterion/fig6_disjoint.png` | redrawn, same content |
| 8.7 | The chain has 48,600 states. | 48,600 | `check regulator` | `outputs/criterion/regulator/` | no |
| 8.7 | Among all 64 regions containing B, the criterion selects B, R, Y, Σ at ε = 0.01, 0.05 and 0.1, and no other region. | 64, 0.01, 0.05, 0.1 | `check regulator` | `outputs/criterion/regulator/` | yes |
| 8.7 | At ε = 0.05 its band is [2.90, 28.16], placed by (a) with the disturbance and the integrity frozen, which are its fixed conditions; Δ_law ≤ 0.0104 against ln 1.05 = … | 0.05, 2.90, 28.16, 0.0104, 1.05, 0.049, 3.21 | `check regulator` | `outputs/criterion/regulator/` | partly |
| 8.7 | Every proper sub-region fails own return by more than 2.7 nats. | 2.7 | `check regulator` | `outputs/criterion/regulator/` | no |
| 8.7 | The slow atoms stay outside by the band: in a region holding I or C, the integrity's wear or the regime's switching is a slow mode of the region's projected chain within … | 1000, 61 | `check regulator` | `outputs/criterion/regulator/` | partly |
| 8.7 | The region B, R, Y, Σ, W is excluded by interaction at ε = 0.05 and 0.1, since cutting W from the rest loses nothing. | 0.05, 0.1 | `check regulator` | `outputs/criterion/regulator/` | yes |
| 8.7 | The criterion selects B, R, Y at every ε, again uniquely among the 64 regions. | 64 | `check regulator` | `outputs/criterion/regulator/` | yes |
| 8.7 | At ε = 0.01 its band is narrow, [2.71, 3.05], and closes when the measured settling time of Section 10 replaces t_0, so the comparison with the regulator rests on ε = 0.05 and 0.1. | 0.01, 2.71, 3.05, 0.05, 0.1 | `check settling` | `outputs/criterion/settling/`, `outputs/criterion/regulator/` | yes |
| 8.7 | The region holding Σ is admitted at ε = 0.05 and 0.1 and is dropped by minimality. | 0.05, 0.1 | `check regulator` | `outputs/criterion/regulator/` | yes |
| 8.7 | The label does not need Σ's reaction: with Σ's moves averaged, neither value of B, R, Y's label leaks faster by more than the tolerance allows (Δ_law ≤ 0.016 against ln … | 0.016, 1.05, 0.049, 0.05 | `check regulator` | `outputs/criterion/regulator/` | partly |
| 8.7 | The body in this variant is broken 0.63 of the time, against 0.19 in the regulator; the verdict tracks which variables the label needs, whatever their success. | 0.63, 0.19 | `check regulator` | `outputs/criterion/regulator/` | no |
| 8.7 | The criterion selects B, R, Y, Σ, Σ_2 at ε = 0.05 and 0.1, and the band is empty at 0.01. | 0.05, 0.1, 0.01 | `check two_setters` | `outputs/self-record/two-setters/` | yes |
| 8.7 | Cutting either setter off raises the intact body's leak about 4.5-fold while the broken value's leak barely moves, so the interaction gap is at least 1.48 nats, carried … | 4.5, 1.48 | `check two_setters` | `outputs/self-record/two-setters/` | partly |
| 8.7 | In the second, a plant X is held by two leaky integral controllers U_1 and U_2, and the criterion selects X, U_1, U_2 at ε = 0.05 and 0.1, with equal or unequal gains. | 0.05, 0.1 | `check redundancy` | `outputs/criterion/redundancy/` | yes |
| 8.7 | **Figure 7.** The regulator. (a) The seven atoms and their couplings, with the selected region B, R, Y, Σ outlined. (b) The selected … | (figure) | `check figures`, `check regulator` | `outputs/figures/criterion/fig7_regulator.png` | redrawn, same content |
| 8.8 | **Table 5.** Selection when a published rule sets the gain, among the nine regions formed from B with any of R, Y, Σ and from the … | (table) | `check ports` | `outputs/criterion/ports/` | every entry |
| 8.8 | Every region holding the rule's variable has an empty band: its lower edge t_0, at least 313 time units and unbounded for Sage–Husa, lies above τ_hi ≤ 30. | 313, 30 | `check ports` | `outputs/criterion/ports/` | partly |
| 8.8 | Runs on the Sage–Husa, Eq. 55 and Feldman–Friston rules sped the variable's clock up to 256 times with the rule otherwise unchanged, and each of the four regions evaluated that hold the body and the variable, alone or with R or Y, kept an empty band. | 256 | `check port_clocks` | `outputs/criterion/port-clocks/` | yes |
| 8.8 | Shortening the rule's memory 256 times opens the band for Eq. 55 and Feldman–Friston at ε = 0.1, and {B, R, Y} is still the region selected. | 256, 0.1 | `check port_clocks` | `outputs/criterion/port-clocks/` | yes |
| 8.8 | Where nothing is selected, {B, R, Y} fails by an empty band or, for the Eq. 17 rule, by own return; run blind to the readings, the Eq. 17 rule lets {B, R, Y} be selected … | 0.05, 0.1 | `check ports` | `outputs/criterion/ports/` | yes |
| 8.8 | Every port holds the body worse than the self-record does (broken 0.66 to 0.78 of the time against 0.19), which bears on no verdict. | 0.66, 0.78, 0.19 | `check ports` | `outputs/criterion/ports/` | partly |
| 8.9 | A second engine, written from Appendix A's specification with only the chain definitions taken from the original code, recomputed 51 verdicts and values on the holder … | 51 | `check numerics` | `outputs/criterion/numerics/second_engine_counts.json` | yes |
| 9 | On this one designed model, with flow dependence read from the chain's half-rates, blankets register the difference between the regulator and its error-size variant only … | 94, 138 | `check blankets` | `outputs/criterion/regulator/region_set/*.blanket.json` | yes |
| 9 | The aggregates do not fix the label: on the slowly tilted ball the two-group split is the tilt, for which the criterion selects no region, and on the slaving chains one split matches the signs of both driver and follower, whose regions differ. | (none) | `check pcca` | `outputs/criterion/pcca/`, `outputs/criterion/clauses/` | yes |
| 9 | Integrated information theory's exclusion postulate selects, among overlapping candidate systems with positive integrated information, the one with maximal integrated … | 4.0 | the cited source | — | — |
| 9 | A comparison on a shared case would need a discrete update grain and IIT 4.0's grain selection, and is left open. | 4.0 | the cited source | — | — |
| 10 | Two declared constants move reported verdicts: a floor of ln 10 in place of ln 2 removes the toggle switch's selection in its near-cusp regime at ε = 0.2 and … | 10, 0.2 | `check numerics` | `outputs/criterion/numerics/` | yes |
| 10 | For a region of one coordinate the projected chain is reversible and t_0 is exact. | (none) | `check settling` | `outputs/criterion/settling/` | yes |
| 10 | On the non-reversible selections the norm of the projected killed propagator takes up to 1.6 times t_0 to fall by a factor e, and 2.95 times for the toggle switch under L_O in R1, whose band has ample room. | 1.6, 2.95 | `check settling` | `outputs/criterion/settling/` | yes |
| 10 | Replacing t_0 by the settling time measured by the norm, or from the worst starting state against a reversible baseline, removes one selection, the error-size variant's at ε = 0.01 (Section 8.7). | 0.01 | `check settling` | `outputs/criterion/settling/` | yes |
| 10 | A third measure fixed in advance, which starts from the restricted stationary law, would empty the bands of four further regions; those starts settle in under half of t_0, and the measure flags them only because its reversible baseline settles sooner still. | (four, half) | `check settling` | `outputs/criterion/settling/` | yes |
| 10 | The computed chains have up to 113,400 states, in the published-rule ports of Section 8.8, and up to ten parts. | 113,400 | `check ports` | `outputs/criterion/ports/run/` | no |
| 10 | Each clause was removed in turn on 41 rows, a row being one chain with one label, taken from the cases of this paper and from constructions with overlapping regions. | 41 | `check clauses` | `outputs/criterion/clauses/` | yes |
| 10 | Removing own return changed the selection on 13 rows. | 13 | `check clauses` | `outputs/criterion/clauses/` | yes |
| 10 | Removing the band's lower edge or minimality changed 4 each, interaction 3, and non-degeneracy and the floor 1 each. | 4, 3, 1 | `check clauses` | `outputs/criterion/clauses/` | yes |
| 10 | Removing the placement condition or the copy test changed none, and on three rows the two exclude the same region and so hide each other. | (none, three) | `check clauses` | `outputs/criterion/clauses/` | yes |
| 11 | On textbook systems whose expected answers were read from their literatures before any chain was built, and scored once before the criterion was fixed, the criterion … | 88, 110 | `check textbook` | `outputs/criterion/textbook/` | yes |
| Appendix A | For the label window of Definition 9, take the projected generator's right eigenvectors f_j for the nonzero eigenvalues, center each and the label indicator 1_A_1 under … | 10⁻³ | declared in `src/bmcrit/region.py` | — | — |
| Appendix A | Spans are sampled at ratio 1 + ε, capped at 400 per region, and the clauses are assumed to hold between samples as at their neighbors. | 400 | declared in `src/bmcrit/region.py` | — | — |
| Appendix A | The balanced marginal c_S (Definition 6); the floor's ln 2 (Definition 9); the 400-span cap (A.7); the relative separation 10⁻³ for distinct relaxation times (Definition … | 400, 10⁻³ | declared in `src/bmcrit/region.py` | — | — |
| Appendix B | The ratio τ_hi/(t_exit ln(1/(1-ε))) at ε = 0.05, with t_exit from the full chain, ranges from 0.53 (the weak follower of a driver block) to 2.00 (the six-spin block) … | 0.05, 0.53, 2.00 | `check numerics` | `outputs/criterion/numerics/stored_tables.json` | yes |
| Appendix B | Over the designed regions with ε^*_R > 10⁻², the smallest ε at which τ_hi ≥ t_0 lies between 0.46 and 0.84 times ε^*_R. | 10⁻², 0.46, 0.84 | `check numerics` | `outputs/criterion/numerics/stored_tables.json` | no |
| Appendix B | The cut at 10⁻² keeps the comparison above the scan's floor of 0.005; the two regions below the cut whose band's fine end lies inside the scan give ratios 0.64 and 0.67, … | 10⁻², 0.005, 0.64, 0.67 | `check numerics` | `outputs/criterion/numerics/stored_tables.json` | no |
| Appendix B | Freezing p removes those flips, and averaging p out of the region's rates removes the bias toward g(p) that holds the label, so each of the two laws changes the leak by … | 10⁻³, 10⁻⁶ | `check holders` | `outputs/criterion/holders/records.json` | yes |
| Appendix B | Fano's inequality for a binary label without tie states gives H(L e_pa) ≤ h(P_e), with h the binary entropy, so P_e ≤ ε requires I(L; e_pa)/H(L) ≥ 1 - h(ε)/H(L); at ε = … | 0.05, 0.714 | `check holders` | `outputs/criterion/holders/records.json` | no |
| Appendix C | The ball's position x ∈ 0, …, 9 moves to x 1 at rate exp(-[U(x 1) - U(x)]/(2T)), reflecting at the ends, with T = 0.5 and U(x) = 5 ((x - 4.5)^2/2.5^2 - 1)^2, a double … | 0.5, 4.5 | declared in `src/bmcrit/dense/holders.py` | — | — |
| Appendix C | A tilt t ∈ 0, 1 adds h(x - 4.5)/4.5 to U and flips at rate r in each direction, independently of the ball. | 4.5 | declared in `src/bmcrit/dense/holders.py` | — | — |
| Appendix C | Cases: fixed bowl (a one-state bowl atom); strong tilt, h = 3, with r = 10⁻⁶, 10⁻³, 30 and 3000; weak tilt, h = 0.3, r = 10⁻⁶; the two-tilt ball, a weak tilt (h = 0.3, r … | 10⁻⁶, 10⁻³, 30, 3000, 0.3 | `check holders` | `outputs/criterion/holders/records.json` | partly |
| Appendix C | The atom in a trap uses U(x) = 1.5 (x - c_p)^2 with the trap's center c_p ∈ 2, 7 moving at rate 10⁻⁶ or 10⁻³, or fixed; its label is the atom's place, x ≥ 5. | 1.5, 10⁻⁶, 10⁻³ | declared in `src/bmcrit/dense/holders.py` | — | — |
| Appendix C | The flame's heat θ ∈ 0, …, 9 rises at rate s u_θ with u = (0.2, 0.2, 0.2, 0.4, 1.0, 2.5, 2.5, 2.5, 2.5) and falls at rate 1; the label is lit, θ ≥ 5. | 0.2, 0.4, 1.0, 2.5 | declared in `src/bmcrit/dense/holders.py` | — | — |
| Appendix C | In the looped flame a supply atom σ ∈ 0, 1 sets s = 1 or 0.8, and switches to 1 at rate 0.5 while the flame is lit and to 0 at rate 0.5 while it is unlit. | 0.8, 0.5 | declared in `src/bmcrit/dense/holders.py` | — | — |
| Appendix C | Table C1 gives the verdicts at ε = 0.05 and across the grid, from a stable stationary solve. | 0.05 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| Appendix C | **Table C1.** Holder cases at ε = 0.05. | (table) | `check holders` | `outputs/criterion/holders/records.json` | every entry |
| Appendix C | The weak tilt is the named fixed condition at 0.01 to 0.05; at 0.1 and 0.2 the averaged law already reproduces the leak and no condition is named. | 0.01, 0.05, 0.1, 0.2 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| Appendix C | The two-tilt ball combines a weak tilt flipping at 10⁻⁶, which informs the well, with a strong tilt flipping at 30, which causes the exits. | 10⁻⁶, 30 | `check holders` | `outputs/criterion/holders/records.json` | yes |
| Appendix C | It is the one computed case whose label places itself only with a frozen set: the unconditioned gate fails (TV_∅ = 0.2929), every (a) placement fails at the top, and … | 4.6 × 10⁻⁶ | `check holders` | `outputs/criterion/holders/records.json` | yes |
| Appendix C | Verdicts at ε = 0.05, admission intervals and the knife-edge values of Table 2 are in the reproduction package with the chains. | 0.05 | `check designed` | `outputs/criterion/designed/rows.json` | — |
| Appendix C | A continuous coordinate z on [-1.5, 1.5] becomes a grid of n points, z_i = -1.5 + h(i + 1/2), h = 3/n, with moves to neighbors at rate (T/h^2)exp(-[U(z_i1) - … | 1.5 | declared in `src/bmcrit/textbook/cases.py` | — | — |
| Appendix C | Particle X, n = 40, T = 1, U(x) = Δ V_ (x^2 - 1)^2 with Δ V = 6 or 11 by the barrier state , which flips at rate γ each way independently of the particle. | 40, 11 | declared in `src/bmcrit/textbook/cases.py` | — | — |
| Appendix C | Static escape rates μ_- = 1.34 × 10⁻² and μ_+ = 1.65 × 10⁻⁴. | 1.34 × 10⁻², 1.65 × 10⁻⁴ | declared in `src/bmcrit/textbook/cases.py` | — | — |
| Appendix C | Regimes γ = μ_+/300 (slow), √(μ_+μ_-) and μ_-/4 (intermediate), 100μ_- (resonant) and 3000 (average barrier). | 3000 | declared in `src/bmcrit/textbook/cases.py` | — | — |
| Appendix C | Slow variable Y_s, n = 40, T = 1, U(y) = 5(y^2 - 1)^2 - 12.25 j y, forced by weather W_s, an Ehrenfest chain on j ∈ -4, …, 4 with relaxation time 8.33 × 10⁻⁴, a … | 40, 12.25, 8.33 × 10⁻⁴ | declared in `src/bmcrit/textbook/cases.py` | — | — |
| Appendix C | Driver Z, n = 30, T = 0.25, U(z) = Δ V (z^2 - 1)^2, autonomous; follower F, n = 60, U(f) = (κ/2)(f - z)^2. | 30, 0.25, 60 | declared in `src/bmcrit/textbook/cases.py` | — | — |
| Appendix C | Regime 1: Δ V = 1, κ = 100, T_F = 4, the driver flipping within the follower's label time. | 100 | declared in `src/bmcrit/textbook/cases.py` | — | — |
| Appendix C | Regime 2: Δ V = 2.5, κ = 200, T_F = 14.58, the follower's own excursions across zero far more frequent than the driver's flips. | 2.5, 200, 14.58 | declared in `src/bmcrit/textbook/cases.py` | — | — |
| Appendix C | Repressor copy numbers n_U, n_V ∈ 0, …, 80; operators O_U, O_V free or bound. | 80 | declared in `src/bmcrit/toggle/chain.py` | — | — |
| Appendix C | A protein is born at rate g = 40 while its own operator is free, dies at rate n, and binds the opposing operator at rate h n(n-1)/2, which unbinds at rate f = 1000; … | 40, 1000 | declared in `src/bmcrit/toggle/chain.py` | — | — |
| Appendix C | R1: h = 125 (α = 10); | 125, 10 | declared in `src/bmcrit/toggle/chain.py` | — | — |
| Appendix C | R2: h = 7.8125 (α = 2.5, near the cusp at α = 2). | 7.8125, 2.5 | declared in `src/bmcrit/toggle/chain.py` | — | — |
| Appendix C | L_U, n_U above the mean-field saddle (8 in R1, 17 in R2); | 17 | declared in `src/bmcrit/toggle/chain.py` | — | — |
| Appendix C | The third label, n_U > n_V, declares U, V as one part, although U and V are coupled only through the operators, a declaration Definition 1 does not admit; under it 8 of … | 20, 130, 160 | `check toggle` | `outputs/criterion/toggle/` | yes |
| Appendix C | Ball constituents b_1, b_2 and bowl constituents w_1, w_2 on rings of five sites, each pair bound when its members are at most one site apart, with binding barriers 9 … | 10, 0.5, 4.5 | declared in `src/bmcrit/two_objects/chain.py` | — | — |
| Appendix C | Settings: tilt constant (h = 1); tilt flipping at 10⁻⁷ (h = 1); tilt flipping at 2 × 10⁻⁴ with h = 10. | 10⁻⁷, 2 × 10⁻⁴, 10 | declared in `src/bmcrit/two_objects/chain.py` | — | — |
| Appendix C | A ferromagnetic triangle (J = 1, T = 0.6, Glauber) beside a bit that flips at rate r_E ∈ 0.5, 0.01, 0.0005 and reads nothing; and three free spins flipping at rates k, ρ … | 0.6, 0.5, 0.01, 0.0005, 2.2, 30, 200 | declared in `src/bmcrit/disjoint/run.py` | — | — |
| Appendix D | Eigenvector-based stationary solves and double-precision exponentiation are unreliable on the stiff holder chains, whose rates span from 10⁻⁶ to about 5 × 10⁸ and, for … | 10⁻⁶, 5 × 10⁸ | declared in `src/bmcrit/dense/stable.py` | — | — |
| Appendix D | **Table D1.** Accuracy by family. | (table) | `check numerics` | `outputs/criterion/numerics/ and each family's outputs` | no |
| Appendix D | For the holder cases, dense Padé exponentiation is not one of the two propagators: on the slowly flipping tilt and the moving traps, at spans above about 10³, it differs … | 10³, 30 | `check holders` | `outputs/criterion/holders/precision_check.json` | partly |
| Appendix D | The 80- and 120-digit computations agree at every band top to the last printed digit, and a second engine written independently (40-digit eigendecomposition and Padé) … | 80, 120, 40 | `check holders` | `outputs/criterion/holders/precision_check.json` | no |
| Appendix D | On 93 stored closure curves (textbook, toggle, two objects, regulator, holder and designed cases, with both propagators where stored), D_cl rises nowhere by more than … | 93, 10⁻⁶, 0.01, 0.02, 0.05, 0.1, 0.2 | `check numerics` | `outputs/criterion/numerics/` | yes |
| Appendix D | **Table D2.** Ratio of projected to full-chain exit time. | (table) | `check numerics` | `outputs/criterion/numerics/qsd_compare.jsonl` | partly (range; regulator row) |
| Appendix D | Replacing t_0(S) by max_a 1/(λ_2^a - λ_1^a) of the full chain killed on leaving A_a, with every other clause unchanged, leaves the fixed bowl and the fast tilts admitted … | 1.7 × 10⁴, 9.7 × 10³, 300, 23 | `check numerics` | `outputs/criterion/numerics/` | yes |
| Appendix D | Computed within each slice of the frozen parents W, C and I, it still empties the band at ε = 0.01 and 0.05, and at 0.1 it leaves the band [22.2, 60.3]. | 0.01, 0.05, 0.1, 22.2, 60.3 | to be filled at release | — | — |
| Appendix D | Recomputed from the stored gap degrees, a floor of ln 4 in place of ln 2 removes two admissions, both of grains at the ordering coupling β J = 1 at ε = 0.2. | 0.2 | `check numerics` | `outputs/criterion/numerics/` | yes |
| Appendix D | A floor of ln 10 removes 17 coarse-tolerance admissions of grains with β J ≤ 2 and N ≤ 10, the toggle switch's selection in R2 at 0.2, and the three-spin block's … | 10, 17, 0.2 | `check numerics` | `outputs/criterion/numerics/` | yes |
| Appendix D | On the holder and designed cases at the grid tolerances (137 evaluations, 12 of which the cap of 400 binds), caps of 200 and 800 change no verdict and no fixed … | 137, 12, 400, 200, 800 | `check numerics` | `outputs/criterion/numerics/` | yes |
| Appendix D | The toggle switch's stationary mass at the cap of 80 copies is 7.8 × 10⁻⁹ in R1 and 6.5 × 10⁻¹⁰ in R2, and the mass at 70 copies or more is 9.9 × 10⁻⁶ and 9.6 × 10⁻⁷. | 80, 7.8 × 10⁻⁹, 6.5 × 10⁻¹⁰, 70, 9.9 × 10⁻⁶, 9.6 × 10⁻⁷ | `check toggle` | `outputs/criterion/toggle/tail.json` | yes |
| Appendix D | On the holder and designed cases it recomputed 51 verdicts and values, changed no admission and no selection, and agrees with every value reported here except two lists … | 51 | `check numerics` | `outputs/criterion/numerics/` | yes |
| Appendix D | Python 3.13 with NumPy 2.5.3, SciPy 1.18.1 and mpmath 1.4.1; | 3.13, 2.5, 1.18, 1.4 | declared in `requirements.txt` | — | — |
| Appendix E | Seven atoms: the body's strain x on nine points of spacing 0.75 on [-3, 3] plus one broken state (B); the disturbance w and the record's counter-push r, nine points each … | 0.75, 1.5, 48,600 | declared in `src/bmcrit/regulator/model.py` | — | — |
| Appendix E | Regime 0 is noisy and slow (disturbance step 0.002, relaxation 0.001, reading-noise variance 20), regime 1 clear and fast (1, 0.5, 0.02); | 0.002, 0.001, 20, 0.5, 0.02 | declared in `src/bmcrit/regulator/model.py` | — | — |
| Appendix E | C switches at k_C = 5 × 10⁻⁴ each way. | 5 × 10⁻⁴ | declared in `src/bmcrit/regulator/model.py` | — | — |
| Appendix E | The body relaxes at g = 50 with jitter 0.005, breaks when the strain leaves [-3, 3], and is rebuilt at r_b = 2 × 10⁻³. | 50, 0.005, 2 × 10⁻³ | declared in `src/bmcrit/regulator/model.py` | — | — |
| Appendix E | Y refreshes at rate 200 to a draw of the strain plus reading noise, rounded to its grid. | 200 | declared in `src/bmcrit/regulator/model.py` | — | — |
| Appendix E | Σ moves only jointly with a refresh y → y' and only while i = 1: it rises one level when \|y' - y\| > 2.25 and otherwise falls one level with probability 0.1; its levels … | 2.25, 0.1, 7.07, 0.01 | declared in `src/bmcrit/regulator/model.py` | — | — |
| Appendix E | The integrity wears at δ = 10⁻³ and is repaired at 0.05 while B is intact and x = 0. | 10⁻³, 0.05 | declared in `src/bmcrit/regulator/model.py` | — | — |
| Appendix E | The label is L = 1 when B is broken, with stationary mass 0.194, so the label is degenerate at ε = 0.2 and the grid is 0.01, 0.05, 0.1. | 0.194, 0.2, 0.01, 0.05, 0.1 | `check regulator` | `outputs/criterion/regulator/` | no |
| Appendix E | The band tops are τ_hi = 5.20, 28.16 and 60.26. | 5.20, 28.16, 60.26 | `check regulator` | `outputs/criterion/regulator/` | yes |
| Appendix E | The error-size variant differs only in Σ's rise rule, \|y'\| > 2.25: it rises on a large reading, and its gains, gate and rates are the regulator's; its body is broken … | 2.25, 0.628, 3.05, 16.34, 34.91 | `check regulator` | `outputs/criterion/regulator/` | no |
| Appendix E | In the oracle variant Y refreshes alone, and Σ rises at 200 p̄_C and falls at 0.1 × 200 (1 - p̄_C), gated by I, with p̄_C = 0.531 and 1.91 × 10⁻⁴ the regulator's mean … | 200, 0.1, 0.531, 1.91 × 10⁻⁴, 0.368, 5.17, 27.99, 60.86 | `check regulator` | `outputs/criterion/regulator/` | no |
| Appendix E | B, R, Y, Σ has t_0 = 2.902 and gap degree d_k = 4.93. | 2.902, 4.93 | `check regulator` | `outputs/criterion/regulator/` | partly |
| Appendix E | Its bands are [2.902, 5.201] at ε = 0.01, placed by (a) with W, C and I frozen; [2.902, 28.158] at 0.05, with W and I frozen; and [2.902, 60.264] at 0.1, with W frozen. | 2.902, 5.201, 0.01, 28.158, 0.05, 60.264, 0.1 | `check regulator` | `outputs/criterion/regulator/` | partly |
| Appendix E | These frozen parents are its fixed conditions. Δ_law is at most 0.0007, 0.0104 and 0.0287 nats, the interaction gap at least 3.56, 3.21 and 2.80, and the propagators' … | 0.0007, 0.0104, 0.0287, 3.56, 3.21, 2.80, 1.3 × 10⁻⁹ | `check regulator` | `outputs/criterion/regulator/` | yes |
| Appendix E | In the error-size variant B, R, Y has Δ_law at most 0.0025, 0.016 and 0.038. | 0.0025, 0.016, 0.038 | `check regulator` | `outputs/criterion/regulator/` | yes |
| Appendix E | A diagnostic locates B, R, Y's own-return failure: restoring I's reaction in its replaced law leaves that law's leak unchanged (closure exponent 3.214 against 3.215 at … | 3.214, 3.215, 5.2, 0.029, 60 | `check regulator` | `outputs/criterion/regulator/` | partly |
| Appendix E | In a world with the clear regime only, Σ sits at level 0 and barely reacts, and B, R, Y is selected at ε = 0.01 (band [1.000, 5.031], placement (b)); the label is … | 0.01, 1.000, 5.031, 0.043 | `check regulator` | `outputs/criterion/regulator/` | partly |
| Appendix E | Of the 64 regions, the 48 holding I or C are excluded in every variant at every ε by τ_hi < t_0. | 64, 48 | `check regulator` | `outputs/criterion/regulator/` | partly |
| Appendix E | Three of them per variant, with 24,300 or 48,600 states, were not computed; the bound below decides them, and each contains the variant's selection, which is admitted, … | 24,300, 48,600 | `check regulator` | `outputs/criterion/regulator/` | no |
| Appendix E | Table E1 gives the other 16. | 16 | `check regulator` | `outputs/criterion/regulator/` | yes |
| Appendix E | Hence t_0 ≥ 1/δ = 1000 for every region holding I and t_0 ≥ 1/(2k_C) = 1000 for every region holding C, above every τ_hi of the three variants. | 1000 | `check regulator` | `outputs/criterion/regulator/` | yes |
| Appendix E | **Table E1.** Regions containing B and neither I nor C, by variant, at ε = 0.01 / 0.05 / 0.1. OR, own return fails; BE, empty band; … | (table) | `check regulator` | `outputs/criterion/regulator/` | every entry |
| Appendix E | A region adding W to a region without C has the same replaced law, because W's rates depend only on W and C and the only atom whose rates depend on W is B (difference at … | 8 × 10⁻¹⁶ | `check regulator` | `outputs/criterion/regulator/` | yes |
| Appendix E | Such a region therefore fails own return wherever its D-free part does at the band's top; at ε = 0.01 it is excluded by an empty band instead, with t_0 from 4.4 to 8.6 … | 0.01, 4.4, 8.6, 5.2 | `check regulator` | `outputs/criterion/regulator/` | partly |
| Appendix E | In the error-size variant at ε = 0.05, B, R, Y, Σ, W passes interaction by 0.0025 nats (gap 0.0513 against 0.0488) and is dropped by minimality; | 0.05, 0.0025, 0.0513, 0.0488 | `check regulator` | `outputs/criterion/regulator/` | partly |
| Appendix E | B, R, Y, W fails it by 0.0095. | 0.0095 | `check regulator` | `outputs/criterion/regulator/` | yes |
| Appendix E | In the regulator, π_S puts weight 0.81 on intact states where c_S puts 0.5. | 0.81, 0.5 | `check regulator` | `outputs/criterion/regulator/` | no |
| Appendix E | In the regulator, B, R, Y fails own return under π_S with Δ_law from 0.27 to 1.20 nats; | 0.27, 1.20 | `check regulator` | `outputs/criterion/regulator/` | no |
| Appendix E | B, R, Y, Σ passes with Δ_law at most 0.0013, 0.0181 and 0.0454, so its own-return margin shrinks from 0.0093 to 0.0087 nats at ε = 0.01 and from 0.0666 to 0.0500 at 0.1. | 0.0013, 0.0181, 0.0454, 0.0093, 0.0087, 0.01, 0.0666, 0.0500, 0.1 | `check regulator` | `outputs/criterion/regulator/` | partly |
| Appendix E | In the error-size variant, B, R, Y passes with Δ_law from -0.52 to -0.49, and B, R, Y, Σ is admitted at 0.05 and 0.1 as under c_S. | 0.52, 0.49, 0.05, 0.1 | `check regulator` | `outputs/criterion/regulator/` | no |
| Appendix E | Under T1 the regulator admits 94 partitions and the error-size variant 138, the regulator's a subset; the 44 partitions admissible only for the variant are those the … | 94, 138, 44 | `check blankets` | `outputs/criterion/regulator/region_set/*.blanket.json` | yes |
| Appendix E | Under T2 both admit the same 82 partitions, under T3 the same 38. | 82, 38 | `check blankets` | `outputs/criterion/regulator/region_set/*.blanket.json` | yes |
| Appendix E | The stationary condition, the conditional mutual information of internal and external atoms given the blanket, is at most 0.003 nats in the regulator and 0.009 in the … | 0.003, 0.009 | `check blankets` | `outputs/criterion/regulator/region_set/*.blanket.json` | yes |
| Appendix E | Each rule replaces Σ's rule and keeps Σ's place: its state moves jointly with Y's refreshes, gated by I, on 7 to 9 levels placed where the rule's gain map gives gains … | 0.01, 7.07 | `check ports` | `outputs/criterion/ports/` | no |
| Appendix E | The filter's port fails at 7 and 9 levels, because rounding its mean onto levels 1.64 nats apart drags its gain below the rule's; finer levels exceed the state budget. | 1.64 | `check ports` | `outputs/criterion/ports/` | no |
| Appendix E | **Table E2.** The nine evaluated regions under each published rule, at ε = 0.01 / 0.05 / 0.1; abbreviations as in Table E1, with adm … | (table) | `check ports` | `outputs/criterion/ports/` | partly (selections) |
