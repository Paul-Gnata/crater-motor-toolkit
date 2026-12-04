"""Genetic algorithm settings and design variable bounds by grain shape (data only)."""
import numpy as np

optSettings = {}

# Choose grain shape to optimize: 'cig', 'cyl' or 'endBurn'
optSettings["grainShape"] = "cyl"

# Define mission targets
optSettings["maxSimulationTime"] = 30                   # Maximum simulation time [s]
optSettings["w"] = np.array([0.2, 1.5, 0.2, 2])         # Fitness weights: mass, impulse, T/W, burn time [-]
optSettings["mRkt"] = 2                                 # Rocket mass without motor [kg]
optSettings["ItotTarget"] = 300                         # Target total impulse [N s]
optSettings["tOpt"] = 3                                 # Target burn time [s]
optSettings["targetTW"] = 7                             # Target thrust to weight ratio [-]

# Define genetic algorithm
optSettings["popSize"] = 1000
optSettings["gens"] = 6
optSettings["mutationRate"] = 0.2
optSettings["eliteCount"] = 2
optSettings["nCoresMax"] = 8                            # Upper limit of parallel workers [-]

# Define design variable bounds [lower, upper]: radii and lengths [m], pressure [bar]
optVarsBounds = {
    "cig": {
        "rpe": [12e-3, 21e-3],
        "Lp": [50e-3, 180e-3],
        "Pc0": [10, 25],
    },
    "cyl": {
        "rpe": [15e-3, 20e-3],
        "rpi": [3e-3, 15e-3],
        "Lp": [50e-3, 220e-3],
        "Pc0": [10, 45],
    },
    "endBurn": {
        "rpe": [18e-3, 21e-3],
        "rpi": [10e-3, 16e-3],
        "Lp": [150e-3, 220e-3],
        "LpH": [50e-3, 170e-3],
        "Pc0": [20, 50],
    },
}
