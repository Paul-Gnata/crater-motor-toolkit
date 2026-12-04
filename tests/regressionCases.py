"""Regression cases of the motor simulator, run with the default settings."""
import copy
import os
import sys

import numpy as np

# Locate repository root from this file, not from the working directory
repoRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repoRoot not in sys.path:
    sys.path.insert(0, repoRoot)

import settingsMotor  # noqa: E402
from src.solidRocketEngineFcs import engineSim  # noqa: E402

# Define cases that run with the current code [m, bar]
cases = {
    "cylExample": {"shape": "cyl", "rpe": 20e-3, "rpi": 7.5e-3, "Lp": 150e-3, "LpH": 0.0, "Pc0": 12},
    "cylHighPc": {"shape": "cyl", "rpe": 18e-3, "rpi": 5e-3, "Lp": 100e-3, "LpH": 0.0, "Pc0": 20},
    "cigNeutral": {"shape": "cig", "rpe": 18e-3, "rpi": 0.0, "Lp": 30e-3, "LpH": 0.0, "Pc0": 15},
    "cigDecay": {"shape": "cig", "rpe": 18e-3, "rpi": 0.0, "Lp": 20e-3, "LpH": 0.0, "Pc0": 25},
}

# Define cases that fail with the current code [m, bar]
expectedFailures = {
    "endBurnMid": {"shape": "endBurn", "rpe": 20e-3, "rpi": 12e-3, "Lp": 200e-3, "LpH": 100e-3, "Pc0": 30},
    "cigOptBounds": {"shape": "cig", "rpe": 18e-3, "rpi": 0.0, "Lp": 120e-3, "LpH": 0.0, "Pc0": 20},
}

# Define compared outputs
scalarKeys = {
    "perfo": ["Itot"],
    "nzl": ["At", "Ae", "rt", "rc", "re", "Lnzl", "mNzl", "nzlEps", "nzlLoss"],
    "chamber": ["Lch", "mCh", "mLin", "rInCh", "rOutCh"],
}
curveKeys = ["T", "Pc", "mfrp", "Isp", "mProp", "mass", "xcg", "Ixx", "Iyy"]


def runCase(case: dict) -> dict:
    """Run one case (inputs in m and bar) and return SI scalars and curves (Pc in bar)."""
    # Copy default settings so that cases do not affect each other
    settings = copy.deepcopy(settingsMotor.settings)
    settings["grainShape"] = case["shape"]
    optVars = {key: case[key] for key in ("rpe", "rpi", "Lp", "LpH", "Pc0")}

    # Simulate engine
    chamber, nzl, perfo = engineSim(settings, optVars)

    # Collect scalar outputs
    groups = {"perfo": perfo, "nzl": nzl, "chamber": chamber}
    scalars = {}
    for groupName, keys in scalarKeys.items():
        for key in keys:
            scalars[groupName + "." + key] = float(np.asarray(groups[groupName][key]).item())
    scalars["perfo.tb"] = float(perfo["t"][-1])
    scalars["perfo.PcMax"] = float(np.max(perfo["Pc"]))

    # Collect time histories
    curves = {"t": np.asarray(perfo["t"], dtype=float).tolist()}
    for key in curveKeys:
        curves[key] = np.asarray(perfo[key], dtype=float).tolist()

    return {"scalars": scalars, "curves": curves}
