# Regression baseline

Outputs of the simulator **as it was before any refactoring**, used to check
that later changes do not alter the results unintentionally.

## How to use

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest
```

If a change is *meant* to alter the results (a physics fix, a new model),
regenerate the references and commit them together with that change:

```bash
.venv/bin/python tests/generateBaseline.py
```

## What is compared

- **Scalars** (total impulse, burn time, max pressure, nozzle and chamber
  geometry and masses): relative tolerance `1e-4`.
- **Curves** (thrust, pressure, mass flow, Isp, propellant mass, total mass,
  CG, inertia): interpolated on a common 200-point time grid, max error
  normalised by the curve's maximum `<= 1e-3`. The adaptive ODE solver may take
  different steps after a refactor, so raw arrays are not compared.

A 0.1 % change in `etacS` makes the tests fail, so the tolerances are tight
enough to catch small physical changes.

Each reference file records the git commit and the Python, NumPy and SciPy
versions it was generated with. The `cylExample` case uses the same inputs as
`examples/sim_202505161502_cyl.*`. Its burn time differs from that file by
about 1e-5 relative, which is consistent with a different SciPy version.

## Cases

| Case | Shape | rpe [mm] | rpi [mm] | Lp [mm] | Pc0 [bar] | Itot [Ns] | tb [s] | Pc max [bar] |
|---|---|---|---|---|---|---|---|---|
| `cylExample` | cyl | 20 | 7.5 | 150 | 12 | 296.26 | 1.596 | 22.35 |
| `cylHighPc` | cyl | 18 | 5 | 100 | 20 | 156.98 | 1.647 | 46.16 |
| `cigNeutral` | cig | 18 | - | 30 | 15 | 50.97 | 3.011 | 15.48 |
| `cigDecay` | cig | 18 | - | 20 | 25 | 21.36 | 2.394 | 25.00 |

## Known failures (found while building the baseline)

These are kept as tests that expect an exception. When one of them starts
working, its test fails: move the case to `cases` in `tests/regressionCases.py` and regenerate.

1. **endBurn never completes.** Over 162 combinations of rpe, rpi, Lp, LpH and
   Pc0 no simulation finished. Errors: pressure outside the CEA table
   (5-100 bar, including negative values during BDF trial steps) and one
   `cannot unpack non-iterable NoneType` from `engineDesign`.
2. **Cigarette grains inside the optimizer bounds fail.** With Lp >= 50 mm
   (the optimizer's lower bound) the pressure falls below 5 bar before burnout.
   The burn area is constant while the throat erodes at a constant 0.5 mm/s, so
   pressure decays during the whole burn. Only grains of about 10-30 mm run.
   In the optimizer these failures are hidden by a bare `except`.
3. **No handling outside the CEA table.** `interpMat` and `burningRateKNSB`
   raise when pressure leaves their range instead of clamping or extrapolating.

Other observations, not tested:

- `interpMat` reloads the `.mat` file from disk on every call (3 times per ODE
  right-hand-side evaluation): about 0.1 ms per call against about 1 µs with
  the table kept in memory.
- The `cigNeutral` case is close to the edge of the CEA table: with `etacS`
  changed from 0.900 to 0.901 its pressure drops below 5 bar and the
  simulation raises. Small input changes can turn a valid case into a crash.
- In the cigarette cases a higher initial pressure gives a *lower* total
  impulse (e.g. rpe 18 mm, Lp 10 mm: 18.4 Ns at 15 bar, 14.3 Ns at 40 bar),
  because the pressure collapses quickly. The burn rate law and the throat
  erosion model need review.
