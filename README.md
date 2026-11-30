# crater-motor-toolkit

Sizing tools for the KNSB solid rocket motor of **Crater**, a fin-controlled rocket.

## Context

**SkyWAR** was a side project started by former members of [Skyward Experimental Rocketry](https://www.skywarder.eu). It lasted less than a year. The goal was a fin-controlled rocket powered by a solid motor. The propellant was cast in house, and the motor case was filament-wound by the team's structures lead, who had held the same role on Skyward's Gemini rocket.

My part was optimising the propellant grain. The code finds the grain geometry and initial chamber pressure that meet the rocket's performance targets within geometric bounds. The KNSB ballistic data (burn rate law, CEA properties) come from publicly available sources.

## Tools

The toolkit has two entry points:

- **`mainOptimizer.py`**: a genetic algorithm that searches the grain geometry (outer/inner radius, length) and initial chamber pressure to hit a target total impulse, burn time and thrust-to-weight ratio for a given rocket mass. Evaluation runs in parallel across CPU cores.
- **`mainSimulator.py`**: simulates a single motor design (internal ballistics, nozzle sizing, performance) and exports thrust and mass/inertia curves to JSON for flight simulation.

## Grain shapes

| `grainShape` | Geometry |
|---|---|
| `cyl` | Hollow cylinder, burning on the inner port |
| `endBurn` | End-burner with a hollow section |
| `cig` | Cigarette (end-burning) grain |

## How it works

1. Combustion properties (chamber temperature, gas constant, γ) are interpolated from CEA tables in `CEA/*.mat` as a function of chamber pressure.
2. The burn rate follows the KNSB pressure law (`burningRateKNSB`).
3. The pressure evolution and grain regression are solved as an ODE system (`scipy.integrate.solve_ivp`, BDF).
4. The nozzle is sized from the throat area, with convergent/divergent angles and an erosion allowance.
5. Performance (thrust, total impulse, burn time, centre of mass, inertia) is integrated over the burn.
6. The optimizer scores each design with a weighted fitness function and evolves the population (tournament selection, crossover, mutation, elitism).

## Usage

```bash
pip install -r requirements.txt
```

Edit `settingsOptimizer.py` (propellant, nozzle, structural parameters, targets, GA population and generations, design-variable bounds), then:

```bash
python mainOptimizer.py   # writes opt_<datetime>_<shape>.txt
python mainSimulator.py   # writes sim_<datetime>_<shape>.txt and .json
```

`examples/` contains a simulator output for a cylindrical grain (Ø40 mm × 150 mm, ~296 Ns total impulse, 1.6 s burn time).

## Known limitations

- `src/optimizerFcsCig.py` imports `utils.visualize.dynamic`, which is not included in this repository, so the `cig` shape does not run as is.
- Plots use the Palatino Linotype font; matplotlib falls back to its default font if it is missing.

## Structure

```
mainOptimizer.py          GA entry point
mainSimulator.py          single-design simulation and JSON export
settingsOptimizer.py      all inputs and design-variable bounds
src/solidRocketEngineFcs.py   engine design, internal ballistics, nozzle, performance
src/optimizerFcs*.py      GA operators per grain shape
CEA/                      CEA lookup tables (.mat)
examples/                 sample simulator output
```

Author: Paolo Gnata
