# The Account: computations on the minimal model

The Boundary Monism Account (the Account) is a position essay. This folder lists the statements in it that rest on
computations in this repository, and how to reproduce each one.

```
python papers/account/reproduce.py            # both checks below (about 12 minutes on one core)
python papers/account/reproduce.py --quick    # smaller recomputations (under a minute)
python -m bmcrit.check moment                 # one check
```

| Check | Account | Recomputed from the code | Read from the stored outputs |
|---|---|---|---|
| `moment` | Section 11 | the evaluation of the criteria from the stored run files; chosen arms of chosen worlds (quick: held gains only; full: also the self-record working) | the values over every one-regime world, the worlds that switch volatility, the verdicts |
| `quality` | Section 9 | every stored value | |

## Section 11: the moment and the specious present

> In the minimal model both quantities are computed. The present spans a few moments, far longer than the self-record's
> memory of its own setting, and the two move together: noise and the world's volatility lengthen or shorten both, and
> how fast that volatility changes moves neither.

The model is the regulator of the self-record paper (`bmcrit.regulator.model`) with its body held intact by
intervention. Times are in the model's time units.

- **Moment**: the time for the expected mismatch between the record and the world, left by a surprise of one grid step,
  to fall by a factor e.
- **Specious present**: the lag beyond which the record's law keeps at most 5% of its dependence on its own earlier
  state.
- **Memory of the self-record's setting**: the same lag, read on the self-record's level alone.

A one-regime world has a fixed volatility (the disturbance's step variance q) and a fixed reading noise variance. The
values come from the preregistered run stamped 2026-12-16, whose criteria were fixed on 2026-12-15. "Moves" in those
criteria means a change of at least 25%. They are evaluated with the self-record's wear held off.

| Statement | Values | Output in `outputs/account/moment/` | Command |
|---|---|---|---|
| The present spans a few moments | specious present over moment, 2.55 to 2.98 over the one-regime worlds | `runs/one_*.json` | `python -m bmcrit.check moment` |
| far longer than the self-record's memory of its own setting | specious present over that memory, 2.6 (clear readings) to 785 (noisy readings, slow world); the memory is 0.032 to 0.158 | `runs/one_*.json` | the same |
| noise lengthens or shortens both | from the clearest to the noisiest readings of the slow world, the moment goes from 0.145 to 9.45 and the specious present from 0.406 to 25.2; both grow with noise at every volatility | `runs/one_*.json` | the same |
| the world's volatility lengthens or shortens both | from the slow to the fast world at noise variance 6.32, ln moment changes by -0.377 and ln specious present by -0.437 (at variance 2: -0.304 and -0.381) | `runs/one_*.json` | the same |
| how fast that volatility changes moves neither | over switching rates 0.0005 to 0.05, ln moment changes by at most 0.040 and ln specious present by at most 0.095 | `analysis.json`, from `runs/vol_*.json` | the same |
| the two move together | ln (specious present / moment) changes by at most 0.077 when the volatility changes | `analysis.json` | the same |

Scope of these statements:

- Volatility moves the two quantities at intermediate and high noise, most at noise variance 2 and 6.32. With clear
  readings (noise variance 0.2 or less) they change by under 2%. At noise variance 20 the change stays under the
  25% threshold.
- The reach past the self-record's memory holds with wear held off. With wear and repair left in, the self-record
  freezes its setting while worn, and in the noisy slow world its memory grows to 216 time units, against a specious
  present of 229 (`runs/lif_lam20_q0.002.json`). That arm is descriptive and enters no verdict.
- At noise variance 6.32 or more the moment under the working self-record is two to three times shorter than at a gain frozen at
  the self-record's mean gain. The preregistered criterion expecting the two to agree failed.

To regenerate every run file (about two hours on two cores):

```
python -m bmcrit.moment.run OUT 2
python -m bmcrit.moment.analyze OUT
```

The stored runs were made by the code whose hashes are in `outputs/account/moment/code_hashes_at_run.txt`. The package
holds that code with its imports, layout and docstrings changed, and with the retry for a failed stationary solve (in
`bmcrit.moment.chain.stationary`, used by one stored arm) moved into the module.

## Section 9: the quality space

> The minimal model's quality space has been worked out in part. Its records tell apart little more than how hard the
> world has pushed on the body over the last moment and how noisy the readings have been.

The model is the minimal subject model in continuous form: the record R integrates a noisy reading of the body's
strain, and the self-record sets R's gain from the disagreement of a pair of readings. This self-record differs from the
one in the Section 11 computation, which counts large jumps between successive readings.

The history outside the two records over one window is set by intervention, and the records' opening state is held
fixed. The window lasts c over R's gain, with c from 1/2 to ln 20. R's response is then Gaussian, with two coordinates:
its mean, which is the opening value plus the gain times the body's strain summed over the window, and the logarithm of
its spread, which reads the reading noise over the window. The values come from the run dated 2026-11-30.

| Statement | Values | Output in `outputs/account/quality/` | Command |
|---|---|---|---|
| how hard the world has pushed on the body over the last moment | one hard window gives a metric of rank 1 over strain histories; distinguishable cells along it: 2.9 to 7.0 where the gain suits the readings or is eager under noise, 47.6 to 73.4 for a cautious gain held under clear readings | `window.json` | `python -m bmcrit.check quality` |
| how noisy the readings have been | the spread's coordinate has width 4.885 between the two noise regimes | `window.json` | the same |

Scope of these statements:

- The strain summed over the window includes R's own reading noise, returned through the body. With the eager gain and
  clear readings, or the cautious gain and noisy readings, the world's disturbance supplies about 0.47 of that
  coordinate's variance. With the eager gain and noisy readings it supplies almost none.
- The self-record adds a coordinate for the noise regime through its level, and no coordinate for the strain
  (`window.json`, `Sigma`). The probability that it keeps its opening gain through a window is in `opening.json`.
- The window is a posit of this computation: R's time to restore its fit, taken as c over the gain.
