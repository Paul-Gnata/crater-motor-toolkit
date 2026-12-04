# crater-motor-toolkit

Sizing tools for the KNSB solid rocket motor of **Crater**, a fin-controlled rocket.

## Context

**SkyWAR** was a side project started by former members of [Skyward Experimental Rocketry](https://www.skywarder.eu). It lasted less than a year. The goal was a fin-controlled rocket powered by a solid motor. The propellant was cast in house, and the motor case was filament-wound by the team's structures lead, who had held the same role on Skyward's Gemini rocket.

My part was optimising the propellant grain. The code finds the grain geometry and initial chamber pressure that meet the rocket's performance targets within geometric bounds. The KNSB ballistic data (burn rate law, CEA properties) come from publicly available sources.

## Status

This repository is a cleaned-up snapshot of the original code and is no longer developed. The code was restyled and tested against the original results (see [Tests](#tests)); the physics and the genetic algorithms are unchanged, apart from the fixes listed under [Changes from the original code](#changes-from-the-original-code). Known problems are listed under [Known limitations](#known-limitations).

## Tools

The toolkit has two entry points:

- **`mainOptimizer.py`**: a genetic algorithm that searches the grain geometry (outer/inner radius, length) and initial chamber pressure to hit a target total impulse, burn time and thrust-to-weight ratio for a given rocket mass. Evaluation runs in parallel across CPU cores.
- **`mainSimulator.py`**: simulates a single motor design (internal ballistics, nozzle sizing, performance) and exports thrust and mass/inertia curves to JSON for flight simulation.

## Grain shapes

| `grainShape` | Geometry |
|---|---|
| `cyl` | Hollow cylinder, burning on the inner port |
| `endBurn` | Cigarette with a central port of depth `LpH`: the port burns first, then the grain continues as a cigarette or as a cylinder |
| `cig` | Cigarette (end-burning) grain |

## How it works

1. Combustion properties (chamber temperature, gas constant, γ) are interpolated from CEA tables in `cea/*.mat` as a function of chamber pressure.
2. The burn rate follows the KNSB pressure law (`burningRateKNSB`).
3. The pressure evolution and grain regression are solved as an ODE system (`scipy.integrate.solve_ivp`, BDF).
4. The nozzle is sized from the throat area, with convergent/divergent angles and an erosion allowance.
5. Performance (thrust, total impulse, burn time, centre of mass, inertia) is integrated over the burn.
6. The optimizer scores each design with a weighted fitness function and evolves the population (tournament selection, crossover, mutation, elitism).

## Usage

```bash
pip install -r requirements.txt
```

Settings files hold data only:

- `settingsMotor.py`: propellant, CEA grids, nozzle, structure, environment and ODE solver.
- `settingsSimulator.py`: grain shape and design point for `mainSimulator.py`.
- `settingsOptimizer.py`: grain shape, mission targets, GA parameters and design-variable bounds for `mainOptimizer.py`.

Both entry points run from any folder (also with F5 in Spyder):

```bash
python mainSimulator.py   # results/sim<datetime><Shape>/: report.txt, motor.json, settings copies
python mainOptimizer.py   # results/opt<datetime><Shape>/: report.txt, settings copies
```

Each run writes a new folder in `results/` with a copy of the settings files used, so every result can be reproduced.

`examples/` contains a simulator output for a cylindrical grain (Ø40 mm × 150 mm, ~296 Ns total impulse, 1.6 s burn time), produced by the original code.

## Tests

Regression tests compare the simulator with reference outputs of the original code (four cylindrical and cigarette cases, plus cases that are known to fail):

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

Details on cases, tolerances and how to regenerate the references are in [`tests/reference/README.md`](tests/reference/README.md).

## Changes from the original code

- Code style: one-line comments and docstrings with units, type hints, settings split into data-only files.
- CEA tables are read once and kept in memory, and their path is built from the file location instead of the working directory. Results are unchanged.
- Mass and inertia histories are computed with array operations instead of a loop. Results are unchanged.
- **Fix:** the `cyl` and `endBurn` fitness functions added the whole propellant mass history to the engine mass, which made the optimizer crash. They now use the loaded propellant mass.
- **Fix:** removed the import of `utils.visualize.dynamic`, which is not part of this repository, from `src/optimizerFcsCig.py`.
- Removed `src/optimizerFcs.py`, an unfinished generic version of the GA that nothing imported.
- Text reports list grain diameters for every shape and are written in UTF-8.

## Known limitations

Only the `cyl` simulator and optimizer work reliably.

- **`endBurn` never completes a simulation**: the pressure leaves the CEA table (5-100 bar) during the burn.
- **`cig` only runs for short grains** (about 10-30 mm), below the optimizer's lower bound of 50 mm: the burn area is constant while the throat erodes at a constant rate, so the pressure falls below the table range.
- **The `cig` optimizer does not work**: its fitness returns `None` for failed designs, its tournament selection keeps the *highest* fitness, its mutation reads a missing bound (`rpB`), and it returns the last individual of the final population instead of the best one.
- **Pressure outside the CEA table or the burn rate law stops the simulation** instead of being handled.
- **Mass properties**: the axial inertia `Ixx` includes axial parallel-axis terms, and the chamber tube uses only its inner radius.
- `perfo['tb']` holds the time array, not the burn time.
- The motor JSON keeps the key `t_xcg_mass_ixx_iyy_izz` expected by the flight simulator it was written for.
- Plots use the Palatino Linotype font; matplotlib falls back to its default font if it is missing.

More details, with the numbers behind them, are in [`tests/reference/README.md`](tests/reference/README.md).

## Structure

```
mainOptimizer.py              GA entry point
mainSimulator.py              single-design simulation and JSON export
settingsMotor.py              motor, propellant, nozzle and solver inputs
settingsOptimizer.py          targets, GA parameters and design-variable bounds
settingsSimulator.py          simulated design point
src/solidRocketEngineFcs.py   engine design, internal ballistics, nozzle, performance
src/optimizerFcs*.py          GA operators per grain shape
cea/                          CEA lookup tables (.mat)
examples/                     sample simulator output
tests/                        regression tests and reference outputs
```

Author: Paolo Gnata
