<p align="center">
  <a href="https://boundarymonism.com"><picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/mark-light.svg">
    <img src=".github/assets/mark-ink.svg" alt="Boundary Monism" width="72" height="72">
  </picture></a>
</p>

# Reproduction repository: the individuation criterion and the self-record

[![CI](https://github.com/BoundaryMonism/boundary-monism-reproduction/actions/workflows/ci.yml/badge.svg)](https://github.com/BoundaryMonism/boundary-monism-reproduction/actions/workflows/ci.yml) [![Full check](https://github.com/BoundaryMonism/boundary-monism-reproduction/actions/workflows/full-check.yml/badge.svg)](https://github.com/BoundaryMonism/boundary-monism-reproduction/actions/workflows/full-check.yml)

This repository holds the code and the stored run outputs behind published results, and is meant to serve later
papers as well. It currently backs two papers and one position essay:

1. *A Dynamical Criterion for Individuation in Markov Chains* (the criterion paper), in `papers/criterion/`.
2. *The Self-Record: A Testable Criterion for Subjects of Experience* (the self-record paper), in `papers/self-record/`.
3. The Boundary Monism Account (the Account), a position essay, in `papers/account/`.

The package `bmcrit` holds the criterion's engine and every model the papers use: the textbook cases, the regulator
and its variants, the regulator with two self-records, the redundancy model, the published learning rules ported into
the regulator, and the reanalysis of Herce Castañón et al.'s public data. Each paper folder has a README listing every
number, table and figure in that paper, the check that compares it, and the output that holds it. The Account's folder lists the statements in the essay
that rest on computations here.

## Install

Python 3.11 or later. Python 3.12 or later with `requirements.txt` installs the libraries of the stored runs (NumPy
2.5.3, SciPy 1.18.1); Python 3.11 installs NumPy 2.4.6 and SciPy 1.17.1. Values from degenerate eigenproblems (the label
window of the textbook barrier and of the free spins) depend on the processor as well as the library versions, because
OpenBLAS picks its kernels by CPU. By default the checks require every verdict to equal the stored one and report values
that move beyond 1e-9 as DIFF. `BMCRIT_STRICT=1` requires every value to match within 1e-9, which holds on the stored
runs' machine type with the libraries in `requirements.txt`.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install .
```

## Checks

```
make check-quick      # every check with smaller recomputations: about four minutes
make check            # every check in full: about an hour on one core
python -m bmcrit.check holders toggle     # a selection
```

Run from inside the repository (the stored outputs are read from `outputs/`; set `BMCRIT_ROOT` to run from elsewhere).
Each check recomputes part of a result from the model code, compares that part with the stored outputs, and then reads
the paper's numbers from the stored outputs. For every claim it prints the paper location, the value reproduced here,
the paper's value, how the value was obtained (recomputed or stored) and PASS, FAIL, DIFF or SKIP. DIFF marks a known
difference, with its explanation, and does not fail the run: a stored value that differs from the printed one, or a
recomputed value that differs from the stored one beyond 1e-9 while every verdict is equal. SKIP marks a claim not checked in this run: the quick run does not download the OSF data.

| Check | Paper | Recomputed from the code | Read from the stored outputs |
|---|---|---|---|
| `parameters` | both papers, every declared parameter | the rates of the built chains and the constants in the code | |
| `textbook` | criterion, Table 4, Section 8.2 | the barrier and Hasselmann chains propagated and evaluated; the slaving chains evaluated from their stored propagations, with one direct propagation | the agreement scoring inputs; the verdicts at doubled grid resolution (full: the six small cases recomputed) |
| `regulator` | criterion, Section 8.7, Appendix E | two regions and every region holding I or C up to 1,500 projected states | the selection among all 64 regions in three variants, Table E1 |
| `holders` | criterion, Sections 3 to 7, Table C1, Figure 2 | all thirteen holder cases in 80-digit arithmetic, with Figure 2's curves and the 120-digit check | the flame's per-value own-return loss |
| `designed` | criterion, Table 2, Figure 3b | every designed row with its admission interval | |
| `grain` | criterion, Section 8.3, Figure 4 | five arms | the pooled slope, tolerances, subsets and gaps over all arms |
| `toggle` | criterion, Section 8.4, Appendix D.4 | three regions' statistics; both regimes' stationary laws and the mass at the cap | the scoring, selections and own-return margins |
| `two_objects` | criterion, Section 8.5 | every case's verdicts from the stored propagations; two fresh propagations | the scoring against the predictions |
| `disjointness` | criterion, Section 8.6, Figure 6 | the free spins under every declaration; the slowest-bit triangle at the grid tolerances | the selections and overlaps over all arms |
| `redundancy` | criterion, Section 8.7 (two integral controllers) | two regions (quick: one) | the selections and own-return failures |
| `blankets` | criterion, Section 9, Appendix E.5 | the flow-dependence partitions and conditional informations of the regulator and its error-size variant | |
| `numerics` | criterion, Section 3.2, Appendix D | floor sensitivity and every closure curve's statistics; the holder and designed curves and ratios from their chains (full run) | Table D2, the lower-edge controls, the span cap; the second engine's verdicts (quick: three cells afresh) and the lower edge from the full propagator |
| `subject_toy` | (the per-value evaluation) | the minimal subject model's stationary law | the per-value re-decisions |
| `figures` | both papers, every figure | all eleven figures, their plotted content compared with the published figures' (pixel-identical with the matplotlib build that drew them) | |
| `clauses` | criterion, Section 10 (one clause removed at a time) | eight rows (full: every row but the toggle's, the regulator's and eight of the two objects') | the selections of all 41 rows with each clause removed |
| `settling` | criterion, Sections 8.7 and 10 (measured settling) | three regions (full: every region but six of large chains and the toggle switch's two-value arrays; `BMCRIT_FULL=1` adds the six) | the settling measures of every region and the selections read with them |
| `pcca` | criterion, Section 9 (PCCA+ splits) | the splits of the tilted ball and one slaving chain (full: both slaving chains and the criterion on the ball's split) | the selections of the slaving chains |
| `port_clocks` | criterion, Sections 1 and 8.8; self-record, Section 4.3, Appendix C.4 | the control arm at 256 (full: a memory arm, one of its regions and the arm with the largest rates) | lower edges, band tops and regions of every arm |
| `conserved` | criterion, Appendix F | the computed cases of exactly conserved labels (quick: two), the asymmetric switch and the breaking rates | the cross-check against the package's engine |
| `two_setters` | self-record, Appendix B.7 | the two working laws behind the failing candidate; direction for every candidate; four regions | the selection |
| `regulator_conditions` | self-record, Section 3.1, 3.3, Appendix B | the working law at lambda = 1; the window of opposed demands | the loop conditions of the regulator and every control |
| `ports` | criterion Table 5, Section 8.8; self-record Table 2 | one region | the selections, time broken and empty bands under every rule |
| `active_inference` | self-record, Appendix F | the geometry; one simulated case | Tables F.1 and F.2 |
| `herce` | self-record, Section 4.1, Appendix E.2 | the prior-use ratio from the OSF data (downloaded and hash-checked) | |
| `designs` | self-record, Section 4.1, Appendix E | the Fisher–Rao ratios, sample sizes and the precision check; the threshold and linked-design fits (full run) | the fallback design's standard deviation, the fit of the example data |
| `moment` | Account, Section 11 | the evaluation of the criteria from the stored run files; chosen arms (the self-record working: full run) | the values over every world and the verdicts |
| `quality` | Account, Section 9 | every stored value | |

The Herce Castañón data are downloaded from OSF (doi 10.17605/OSF.IO/QYNJG) and checked against stored hashes. If OSF
cannot be reached, point `BMCRIT_HERCE_FALLBACK` at a folder holding the same five files; the check says which source
it used.

`make test` runs the regression tests: a small recomputation of every model family, the figures, and a few stored unit
outputs recomputed and compared (verdicts equal, numbers within 1e-9 relative). `BMCRIT_FULL=1 make test` recomputes
all 243 stored unit outputs, which takes about a day on one core (`BMCRIT_SHARD=i/n` splits it).

## Layout

```
src/bmcrit/              the package
  engine.py              the criterion on one region of a large chain (own return and interaction read value by value)
  region.py              a region's laws on a large chain: replaced law, cut laws, parents, drive, lower edge
  units.py               one evaluation of one region of one model (FAMILY:ARM:REGION)
  linalg.py, kry.py      stationary laws and propagators for large sparse chains
  regulator/             the regulator and its variants, the loop conditions, and the comparison with Markov blankets
  two_setters/           the regulator with two self-records on one gain
  redundancy/            a body held by redundant controllers
  ports/                 published learning rules in the self-record's place
  subject_toy/           the minimal subject model the regulator extends
  dense/                 the criterion on small dense chains; the designed and holder cases
  textbook/              the textbook cases and their evaluation
  spins/                 the criterion on small spin chains with declared parts
  conserved/             exactly conserved labels and their nearly conserved limit
  second/                a second implementation of the criterion, written from the paper's specification alone
  grain/                 the ferromagnetic grain
  disjoint/              the disjointness constructions
  toggle/                the genetic toggle switch
  clauses/               the criterion with one clause removed at a time
  settling/              measured settling of the projected chains against the lower edge
  pcca/                  the two-group PCCA+ split against declared labels
  portclocks/            the published rules with their clocks sped up
  two_objects/           two objects in a bowl
  active_inference/      deep parametric active inference through the loop conditions
  herce/                 fetch and reanalysis of Herce Castañón et al.'s data
  designs/               power and trial costs of the self-record paper's proposed experiments
  moment/                the minimal model's moment and specious present
  quality/               the minimal model's quality space under a window boundary
  numerics.py            the criterion paper's Appendix D tables from the stored outputs
  figures/               the code of every figure in both papers
  repro/                 the reproduction checks
  check.py               runs the checks
papers/criterion/        README with every number, table and figure of the criterion paper
papers/self-record/      the same for the self-record paper
papers/account/          the Account's statements that rest on computations, and how to reproduce them
outputs/                 stored run outputs (outputs/README.md describes them; outputs/ID_MAP.md, their identifiers)
batch/                   builds an AWS Batch bundle from one commit
tests/                   regression tests
.github/workflows/       continuous integration
```

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request, on Python 3.11 and 3.12: it installs the package,
runs `pytest` and runs `make check-quick`. `.github/workflows/full-check.yml` runs `make check` in full, including the
download of the OSF data (retried on network errors), every week and on demand.

## For contributors: one source of truth

Every piece of code behind a published claim lives here, and changes to it are made here. Nothing else keeps a copy:

- Runs on AWS Batch use a bundle built from a commit of this repository (`python batch/make_bundle.py COMMIT`); the
  bundle's manifest records the commit hash, and the manifest is stored with the outputs it produced.
- Experiments elsewhere install this package at a pinned commit (`pip install git+<repository URL>@COMMIT`) and import
  it; they do not copy modules.
- A change to the engine or a model must keep `make test` passing. A change that alters stored numbers needs the
  affected units rerun and their stored outputs replaced in the same change.

## Licenses

Code: MIT (`LICENSE`). Stored outputs in `outputs/`: CC BY 4.0 (`LICENSE-data`). The Herce Castañón et al. data are
downloaded from OSF and are not part of this repository; they remain under their authors' terms.

## How to cite

Cite the paper whose result you use, and this repository for the code and outputs. `CITATION.cff` gives both papers;
DOIs are added at publication.
