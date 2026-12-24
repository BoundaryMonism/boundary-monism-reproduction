# Stored run outputs

These are the outputs of the runs behind both papers' reported numbers. They are licensed CC BY 4.0
(`../LICENSE-data`). The checks (`python -m bmcrit.check`) and the regression tests read them; `ID_MAP.md` gives what
the identifiers inside them mean. Run logs and standard output are not included; every result a log reported is in
the JSON files. Host names and file paths have been removed from the provenance records.

## Criterion paper

| Folder | Contents |
|---|---|
| `criterion/textbook/` | Verdicts of every textbook case at the grid tolerances, with admission intervals (`eval_CASE.json`), and the two propagators' leak curves for every law the clauses compare (`curves_CASE.npz`). |
| `criterion/textbook-refined/` | The same verdicts and curves with every continuous coordinate's grid doubled (Section 8.2). |
| `criterion/regulator/diagnostic.json` | The three closure exponents that locate {B, R, Y}'s own-return failure (Appendix E). |
| `criterion/regulator/units/` | One evaluation per region of the regulator, its error-size and oracle variants and the one-regime worlds, under both readings of the closure exponent (`rows.CR2` is the published criterion). |
| `criterion/regulator/region_set/` | The run over all 64 regions containing B in each variant (`ARM.region.REGION.json`), the same regions with the plain stationary marginal in the replaced law (`ARM.cspi.REGION.json`), the Markov-blanket partitions (`ARM.blanket.json`), the controls that recompute stored regions (`ARM.repro.*.json`) and the summary of all three (`summary.json`). |
| `criterion/regulator/inputs.json` | Band tops per variant and the oracle variant's rate table, as the region runs read them. |
| `criterion/redundancy/` | The redundancy model's runs (`run/`: band tops, stationary laws and every region per arm) and the per-value evaluations of every region (`units/`). |
| `criterion/ports/` | The published-rule ports' runs (`run/`: rule kernels, the loop conditions, the criterion's regions and the simulations behind the fallback rules; `run_pd_rerun/`: the Piray and Daw arm rerun with its empirical kernel) and the per-value evaluations (`units/`). |
| `criterion/ports/fidelity/` | Each port's stationary law at λ = 1 beside a direct simulation of its rule, and the differences judged against the tolerances (`RULE_LEVELS.json`; Appendix E.6 and self-record, Appendix C.2). |
| `criterion/two-objects/units/` | The two objects in a bowl, own return and interaction re-decided per value from the stored propagations. |
| `criterion/subject-toy/units/` | The minimal subject model and its variant, re-decided per value. |
| `criterion/holders/` | The holder cases regenerated with stable numerics: one record per case and grid tolerance (`records.json`), Figure 2's closure curves (`curves.json`) and the 120-digit check of the 80-digit propagator (`precision_check.json`). |
| `criterion/conserved/` | Appendix F's computed cases: the direct statement and the criterion at four breakings (`results_*.json`), the cross-check against the package's engine (`crosscheck.json`), and the asymmetric switch and breaking rates (`asymmetric_residual.json`). |
| `criterion/second-engine/` | The second engine's evaluation of the 13 holder cases at five tolerances (`holders.jsonl`) and of the 16 designed rows at ε = 0.05 (`designed.jsonl`). |
| `criterion/designed/` | The designed cases' generators, stored as data (`chains/CASE.npz`: Q, atom names, sizes, each state's atom values, and the earlier reservoir law per region), the label windows' records the expected answers' rule uses (`window_records.json`), every designed row's verdicts and admission interval (`rows.json`), and the two propagators' difference per row (`eta.json`). |
| `criterion/grain/` | Every grain arm (`arm_NAME.json`: the whole grain, its subsets and the controls) and the analytic checks against the exact lumped chain (`analytic_*.json`). |
| `criterion/toggle/` | The toggle switch: region statistics (`stats_R_LABEL_REGION.json`), verdicts with the accuracy rule (`eval_R_LABEL_REGION.json`), the scoring against the expected answers (`score.txt`), the truncation check (`tail.json`) and the closure curves of both propagators per regime (`closure_R.npz`). The laws' propagation curves (about 190 MB) are not stored; `python -m bmcrit.toggle.driver` regenerates them. |
| `criterion/two-objects/` | Static quantities and propagation curves of every region per setting and label (`SETTING_LABEL.json`, `.npz`), the evaluations (`eval_SETTING_LABEL.json`), and the per-value re-decisions (`units/`). |
| `criterion/disjointness/` | The triangle-and-bit and free-spin constructions under the primary declaration and every other declaration of parts (`arm_NAME.json`) and the baselines. |
| `criterion/subject-toy/` | The minimal subject model and its variant: stationary laws (`inputs/`), the band tops, lower edges and verdicts of the run the per-value re-decision reads (`run_toy/`, `run_variant/`), and the re-decisions (`units/`). |
| `criterion/numerics/` | Appendix D: the tables from stored outputs (`stored_tables.json`: floor sensitivity, closure-curve statistics, the designed cases' ratios), the projected and full-chain exit times (`qsd_compare.jsonl`, `qsd_regulator.json`), the lower edge from the full killed chain (`t0_control_ball.json`, `t0_control_grain.json`), the lower edge from the full propagator, whole and within slices (`full_propagator_edge.json`), the span-cap sensitivity (`cap_sensitivity.json`) and the second engine's agreement counts (`second_engine_counts.json`). |
| `criterion/per-value-evaluation/` | The evaluation of the per-value reading across all model families (`evaluation.json`), the selections predicted for it before the runs (`predicted_selections.json`), the checks on small chains (`local.sym.json`: label symmetry of the textbook and holder chains; `local.rows.json`, `local.flame.json`: own return on the designed and asymmetric holder cases; `local.toggle.json`: interaction on the toggle switch) and the engine's structure tests (`tests.json`). |
| `criterion/clauses/` | One clause removed at a time (Section 10): each row's reference selection (`reference.json`) and, per row, every region's evaluation at each tolerance with every clause read on its own (`cells/ROW.json`). For the toggle switch's and the regulator's rows the files hold the selections under each removal; `-BE` files hold the runs without the band's lower edge. |
| `criterion/settling/` | The measured settling of the projected killed chain of every region (`measures.json`), the toggle switch's two whole-switch labels (`toggle.json`) and each selection with its band tops (`selections.json`). |
| `criterion/pcca/` | The two-group splits of the slowly tilted ball and the two slaving chains, their overlaps with the labels, and the criterion on the ball's split (`splits.json`). |
| `criterion/port-clocks/` | One folder per arm with a rule's clock changed: lower edges, dwell times and the variable's own relaxation (`screen.json`), band tops (`tau.json`) or, on the arms with the largest rates, the leak already reached by span 40 (`leak.json`), and region verdicts (`region.REGION.json`). Used by both papers. |

## Self-record paper

| Folder | Contents |
|---|---|
| `self-record/regulator/run/` | The regulator's runs in every world: the loop conditions (`ARM.json`), the criterion's selection (`ARM.crit.json`, `ARM.region.*.json`) and the analytic baseline (`baselineA.json`). Arms: `design` the regulator; `err_lo`, `err_hi` the error-size variants; `oracle`; `reversed`; `nodiff`; `benign`; `worn` and its frozen levels; `design_noisy`, `design_clear` the one-regime worlds. |
| `self-record/regulator/analysis/` | Fraction of time broken with the self-record working and at fixed gains, in the two-regime and one-regime worlds, and the summary of the loop conditions across arms. |
| `self-record/two-setters/` | The regulator with two self-records: the loop conditions and working laws per λ (`run/`), the criterion's selection (`selection/`), the per-value evaluations (`units/`), and each label value's leak with either setter cut (`cut_leaks.json`). |
| `self-record/designs/` | The proposed experiments' designs (Appendix E): the fit of the example difference-scaling data distributed with the MLDS package (`mlds_fit.json`), the power of the linked design (`power.json`), and the similarity design's power and trial costs (`similarity.json`). |
| `self-record/active-inference/` | The deep parametric active-inference model through the loop conditions (`run/`) and reference arrays from the authors' released notebook, run here for the replication test (`reference/`). |
| `figures/` | Both papers' published figure images, the SHA-256 of each image's pixels (`pixels.json`) and the hash of each figure's plotted content (`content.json`), which the figure check compares against. |
| `self-record/herce/results.json` | The reanalysis of Herce Castañón et al.'s public data. The data themselves are fetched from OSF by `python -m bmcrit.herce.fetch` and checked against stored hashes. |

## The Account

| Folder | Contents |
|---|---|
| `account/moment/` | The moment and specious present of the minimal model: one file per task of `python -m bmcrit.moment.run` (`runs/`), the evaluation of the preregistered criteria (`analysis.json`) and the hashes of the code that made the runs (`code_hashes_at_run.txt`). |
| `account/quality/` | The quality space under a window boundary: the window (`window.json`), the window conditioned on the opening state (`opening.json`) and the hashes of the code and outputs of the run (`source_hashes.txt`). |

Identifiers in these files. In the moment runs, `S` is the self-record working, `F` R's gain frozen at the self-record's
mean gain, `H` with a number a held gain; `q` is the disturbance's step variance, `lam` the reading noise variance and
`kc` the switching rate; `C0` and `C1` are the noisy and clear regimes; `lif` leaves in the self-record's wear and
repair. In `analysis.json`, `C1` is the closed form for the moment at a held gain, `C2a` the moment against that of the
frozen mean gain, `C2b` the moment against the self-record's current level, `C3` the reach of the specious present
against the self-record's memory, `C4` movement with volatility, with the switching rate and separately of one another
(`K106` is the combined verdict), `C5` the moment against the regulator's time band and `LIF` the arms with wear. In the
quality files, `Q1` names R's steady-state variance given the disturbance's whole history.
