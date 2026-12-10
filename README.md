# Reproduction repository: the individuation criterion and the self-record

This repository holds the code and the stored run outputs behind two papers:

1. *A Dynamical Criterion for Individuation in Markov Chains* (the criterion paper), in `papers/criterion/`.
2. *The Self-Record: A Testable Criterion for Subjects of Experience* (the self-record paper), in `papers/self-record/`.

The package `bmcrit` holds the criterion's engine and every model the papers use: the textbook cases, the regulator
and its variants, the regulator with two self-records, the redundancy model, the published learning rules ported into
the regulator, and the reanalysis of Herce Castañón et al.'s public data. Each paper folder has a README listing every
number, table and figure in that paper and how to reproduce it.

This is a working proof of concept. Four checks run end to end; the remaining rows of the paper tables are marked
"to be filled at release".

## Install

Python 3.11 or later. The pinned versions are the ones the stored runs used.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install .
```

## Quick check

```
make check            # or: python -m bmcrit.check
```

Run from inside the repository (the stored outputs are read from `outputs/`; set `BMCRIT_ROOT` to run from elsewhere).
The check runs four reproductions and prints, for each claim, its place in the paper, the value reproduced here, the
paper's value, and PASS or FAIL. It takes about ten minutes on one core.

| Check | Paper | What it does |
|---|---|---|
| `textbook` | criterion, Table 4 | Propagates and evaluates the barrier and Hasselmann chains afresh; evaluates the slaving chains afresh from their stored propagations, with one direct propagation as a spot check; scores agreement with the expected answers. |
| `regulator` | criterion, Section 8.7 and Appendix E | Recomputes a subset of the regulator's 64 regions from the chain and checks it against the stored outputs; derives the selection among all 64 regions and Table E1 from the stored outputs for all three variants. |
| `two_setters` | self-record, Appendix B.7 | Solves the two working laws behind the failing candidate afresh; recomputes direction for every candidate from the stored working laws; recomputes four regions of the selection and derives the selection from the stored outputs. |
| `herce` | self-record, Section 4.1 and Appendix E.2 | Downloads the public data from OSF (doi 10.17605/OSF.IO/QYNJG), checks each file's hash, and recomputes the ratio of prior-induced criterion shifts, 1.56 (95% CI 1.03–2.47). |

Run one check with `python -m bmcrit.check herce`. If OSF cannot be reached, point `BMCRIT_HERCE_FALLBACK` at a folder
holding the same five files; the check says which source it used.

`make test` runs the regression tests: every stored unit output whose original run took under a minute is recomputed
and compared with the stored rows (verdicts equal, numbers within 1e-9 relative). `make test-full` recomputes all of
them, which takes several hours on one core.

## Layout

```
src/bmcrit/            the package
  engine.py            the criterion's evaluation of one region (own return and interaction read value by value)
  units.py             one evaluation of one region of one model (FAMILY:ARM:REGION)
  linalg.py, kry.py    stationary laws and propagators
  regulator/           the regulator and its variants, and the loop conditions
  two_setters/         the regulator with two self-records on one gain
  redundancy/          a body held by redundant controllers
  ports/               published learning rules in the self-record's place
  textbook/            the textbook cases and their evaluation
  herce/               fetch and reanalysis of Herce Castañón et al.'s data
  repro/               the reproduction checks, one module per paper
  check.py             runs the checks
papers/criterion/      README with every number, table and figure of the criterion paper
papers/self-record/    the same for the self-record paper
outputs/criterion/     stored run outputs behind the criterion paper's numbers
outputs/self-record/   stored run outputs behind the self-record paper's numbers
outputs/ID_MAP.md      what the identifiers in the stored outputs mean
batch/                 builds an AWS Batch bundle from one commit
tests/                 regression tests
```

`outputs/` holds only the stored outputs the four checks use. The full set, every unit output of the criterion's
evaluation across all models and the small-chain checks run alongside it, is copied in at release.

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
