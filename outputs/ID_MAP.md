# Identifiers in the stored outputs

The stored outputs keep the identifiers their runs wrote, because the regression tests compare against them value for
value. This file gives what each identifier means.

## Readings of the closure exponent

| Identifier | Meaning |
|---|---|
| `CR2` | The criterion as published: own return and interaction read value by value (each label value's leak on its own). |
| `CR` | The earlier reading through the larger leak of the two values. Kept in each unit output for regression against runs made before the per-value reading; it is not the published criterion. |

Rows under `rows.CR2` are the published verdicts. For a symmetric label the two readings coincide.

## Unit names

A unit file is named `FAMILY_ARM_REGION.json` (the unit `FAMILY:ARM:REGION`), with the region's parts joined by `+`.

| Family | Model | Arms |
|---|---|---|
| `loopv2` | The regulator (criterion paper Section 8.7, Appendix E; self-record paper Section 2.1, Appendix B): regions formed from B and any of R, Y, Sg, and {B, R, Y, Sg, I} | `design` the regulator; `err_lo` the error-size variant; `oracle` the oracle variant; `design_noisy`, `design_clear` the worlds with one regime |
| `regfull` | The regulator's regions that hold the disturbance | as above |
| `two` | The regulator with two self-records on one gain (self-record paper Appendix B.7; criterion paper Section 8.7) | `both_reg` two copies of the regulator's rule; `reg_rev` the second setter on the reversed error-size rule |
| `redund` | A body held by one or two controllers (criterion paper Section 8.7) | `int.*` pure integral controllers, `leak.*` leaky ones; `.single`, `.single2` one controller (gain 1x, 2x); `.dup` two equal copies; `.asym` unequal copies; `.decoupled` a second copy that acts on nothing |
| `bb` | Two objects in a bowl (criterion paper Section 8.5), re-decided under both readings from stored propagations | `M` tilt constant; `F1` tilt flipping at 1e-7; `F2` tilt flipping at 2e-4 with h = 10; regions `well`, `ballcoh`, `bowlcoh` are the labels |
| `toy` | The minimal subject model that the regulator extends, and its variant with a majority broken value | `toy` the subject model; `variant` the variant |
| `ports` | Published learning rules in Sigma's place (criterion paper Section 8.8; self-record paper Section 3.2) | `sh` Sage-Husa; `rb` Bogacz Eq. 55 (Rao-Ballard form); `aif` Feldman-Friston; `bog` Bogacz Eq. 17; `bog_yblind` Eq. 17 blind to the readings; `hgf` hierarchical Gaussian filter; `pd` Piray and Daw |

## Model identifiers outside the units

| Identifier | Meaning |
|---|---|
| designed cases `M4_fed_rs2`, `M4_loop`, `M4_slaved`, `M3_follower`, `M2_Jp0`, `A2`, `A5`, `M3_memory`, `P1_blocks`, `P2_modulated`, `N1_loop`, `N2_follower`, `N2b_follower_weak` | the fed unit, the unit in a reacting loop, the slaved unit, the follower of a moving block (regions `m1 m2`; `h1 ... h4` the four-spin holder block), the independent blocks, the recorder level with a reacting environment, the recorder with joint moves, the memory of a block, the six- and three-spin blocks, the modulated unit, the five-spin loop, the follower of a driver block and its weak version (criterion paper, Appendix C.2 and Table 2) |
| `T4g`, `Q1` (designed rows) | the two families the designed chains were first built in |
| toggle `R1`, `R2`; `L1`, `LU`, `LO` and mirrors `L1m`, `LV`, `LOp` | the two regimes; the labels n_U > n_V, L_U and L_O (criterion paper, Appendix C.4) |
| grain `G_NN_JJ`, `G_NN_JJ:subK`, `U_NN`, `X_NN` | the grain of N spins at beta J; its proper subsets of K spins; the uncoupled control; the gauge copy |
| disjointness `UE_r`, `VD_rho` | the triangle beside a bit flipping at r; three free spins with rate ratio rho |

## Parts (atoms)

| Identifier | Paper name |
|---|---|
| `B` (atom `X`) | the body B (its strain, with one broken state) |
| `D` | the disturbance W |
| `R` | the record R |
| `Y` | the readings Y |
| `Sg` (atom `S`) | the self-record Σ |
| `Sg2` (atom `S2`) | the second self-record Σ₂ |
| `I` | the integrity I |
| `C` | the regime C |
| `X`, `U1`, `U2` | the redundancy model's plant and controllers |

## Other keys

| Key | Meaning |
|---|---|
| `info.accuracy_D5a` | The accuracy check: a second propagator at t0 and τ_hi; `eta` is the largest difference in nats |
| textbook case ids | `A1` barrier, slow; `A2` intermediate, γ = √(μ₊μ₋); `A2b` intermediate, γ = μ₋/4; `A3` resonant; `A4` average barrier; `H1` Hasselmann; `S1`, `S2` the two slaving regimes, with `F` labelling the follower's sign and `D` the driver's |
| `T1`, `T2`, `T3` | Expected answers of the textbook cases: self-held where the answers' lower-edge rule admits it; held; no reduced description |
| `L1` to `L5` (two setters) | The loop conditions: setting, reading, direction, running, holding |
| `S1`, `S2`, `composite` (two setters) | Σ, Σ₂, and the gain read as one setter |
| `C2` (Herce reanalysis) | The ratio of prior-induced criterion shifts; `human`, `blind`, `opt` are the observers, the noise-blind model and the calibrated observer |

## Clause removal (`criterion/clauses/`)

| Identifier | Meaning |
|---|---|
| `TB-CASE` | textbook cases (`S1F`, `S1D`, `S2F`, `S2D`: the slaving chains with the follower's or the driver's sign) |
| `GR-N-J` | the grain of N spins at beta J |
| `UE-r` | the triangle beside a bit flipping at r |
| `F1`, `F2`, `V1`, `V2` | one core with two helpers (F2 adds a helper of opposite sign) or one helper |
| `F4-L1`, `F4-L2` | two cores sharing a binary helper, each core's label |
| `SC-L1`, `SC-L2` | two cores sharing a three-level record, each core's label |
| `TO-S-LABEL` | two objects in a bowl, setting S |
| `TG-R-LABEL` | the toggle switch, regime R, labels `LU` and `LO` |
| `RG-design`, `RG-err`, `RG-oracle` | the regulator, its error-size variant and its oracle variant |
| `ND` | non-degeneracy removed |
| `BE` | the band's lower edge removed |
| `PL` | the placement condition removed; interaction read on every span from t0 |
| `PLtop` | as `PL`, with interaction read at the band's top only |
| `BAND` | `BE` and `PL` together |
| `FL`, `OR`, `IN`, `CT` | the floor, own return, interaction, the copy test removed |
| `SEL` | minimality removed |
| `full` | nothing removed |

## Settling (`criterion/settling/`)

| Identifier | Meaning |
|---|---|
| `FAMILY_CASE_REGION` | the region measured; `TG-R_LABEL` the whole toggle switch |
| `ta` | a label value's lower edge 1/(λ₂ - λ₁) |
| `T1`, `E1` | the span at which the norm of the projected killed propagator has fallen by a factor e, and its ratio to `ta` |
| `T2_d`, `E2_d` | the same from the worst starting state at distance d, over the same ratio on the reversible chain with the same stationary law |
| `T3`, `E3` | the same from the restricted stationary law |
| `*_sym`, `raw_sym` | the values on that reversible chain |
| `defect` | departure from detailed balance |

## Port clocks (`criterion/port-clocks/`)

| Identifier | Meaning |
|---|---|
| `T_RULE_K` | the variable applies its kernel to K - 1 further readings per refresh |
| `M_RULE_K` | the rule's learning rate times K |
| `S_own_K` | the regulator's own Σ with each refresh move made with probability 1/K |
| `sh`, `rb`, `aif` | the rules, as under Unit names |
