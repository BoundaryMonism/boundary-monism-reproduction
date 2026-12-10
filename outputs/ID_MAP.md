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
| `ports` | Published learning rules in Sigma's place (criterion paper Section 8.8; self-record paper Section 3.2) | `sh` Sage-Husa; `rb` Bogacz Eq. 55 (Rao-Ballard form); `aif` Feldman-Friston; `bog` Bogacz Eq. 17; `bog_yblind` Eq. 17 blind to the readings; `hgf` hierarchical Gaussian filter; `pd` Piray and Daw |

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

## Files

| Path | Contents |
|---|---|
| `criterion/regulator/inputs.json` | Band tops per arm and the oracle variant's rate table, as the regulator runs used them |
| `criterion/regulator/units/` | Unit outputs for the regulator's 17 regions free of I and C, per arm |
| `criterion/regulator/region_set/` | Outputs of the run over every region containing B (`ARM.region.REGION.json`), read through the larger leak; used here for the regions holding I or C, which are excluded by their band, a clause both readings share |
| `criterion/textbook/eval_CASE.json`, `curves_CASE.npz` | Verdicts and propagations of the textbook cases |
| `criterion/redundancy/`, `criterion/ports/` | Stored inputs (stationary laws, band tops, rule kernels) and unit outputs for the regression tests |
| `self-record/two-setters/ARM/` | Stationary law in force (`inforce_pi.npy`), band tops, working laws per λ (`working_laws/`), the loop conditions (`conditions.json`, `direction.json`), and the selection read through the larger leak |
| `self-record/two-setters/range_ref.json` | Which λ keep the label holdable at the reference band tops |
| `self-record/herce/results.json` | Results of the reanalysis of Herce Castañón et al.'s data |

## Other keys

| Key | Meaning |
|---|---|
| `info.accuracy_D5a` | The accuracy check: a second propagator at t0 and τ_hi; `eta` is the largest difference in nats |
| textbook case ids | `A1` barrier, slow; `A2` intermediate, γ = √(μ₊μ₋); `A2b` intermediate, γ = μ₋/4; `A3` resonant; `A4` average barrier; `H1` Hasselmann; `S1`, `S2` the two slaving regimes, with `F` labelling the follower's sign and `D` the driver's |
| `T1`, `T2`, `T3` | Expected answers of the textbook cases: self-held where the answers' lower-edge rule admits it; held; no reduced description |
| `L1` to `L5` (two setters) | The loop conditions: setting, reading, direction, running, holding |
| `S1`, `S2`, `composite` (two setters) | Σ, Σ₂, and the gain read as one setter |
| `C2` (Herce reanalysis) | The ratio of prior-induced criterion shifts; `human`, `blind`, `opt` are the observers, the noise-blind model and the calibrated observer |
