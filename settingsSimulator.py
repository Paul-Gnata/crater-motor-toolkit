"""Design point simulated by mainSimulator (data only)."""

# Choose grain shape: 'cig', 'cyl' or 'endBurn'
simGrainShape = "cyl"

# Define design variables: radii and lengths [m], pressure [bar]
simVars = {
    "rpe": 20e-3,
    "rpi": 7.5e-3,
    "Lp": 150e-3,
    "LpH": 169e-3,
    "Pc0": 12,
}
