"""Optimize grain geometry and initial pressure with the genetic algorithm of the chosen grain shape."""
import copy
import datetime
import multiprocessing
import os
import shutil
import sys

import numpy as np

# Make repository modules importable when run with F5 from any folder
repoDir = os.path.dirname(os.path.abspath(__file__))
if repoDir not in sys.path:
    sys.path.insert(0, repoDir)

import settingsMotor  # noqa: E402
import settingsOptimizer  # noqa: E402

# Define report labels of design variables (scale to report units, unit)
varLabels = {
    "rpe": ("Outer grain radius", 1e3, "mm"),
    "rpi": ("Inner port radius", 1e3, "mm"),
    "Lp": ("Total grain length", 1e3, "mm"),
    "LpH": ("Inner hole depth", 1e3, "mm"),
    "Pc0": ("Initial chamber pressure", 1, "bar"),
}


def writeOptReport(settings: dict, bestEngine: dict, varKeys: list, fileName: str) -> None:
    """Write GA inputs and best design variables (lengths in mm, pressure in bar) to a text file."""
    # Describe inputs
    lines = [
        "BEST ENGINE RESULTS, WITH INPUTS:",
        f"\t- Population size: {settings['popSize']}",
        f"\t- Generations: {settings['gens']}",
        f"\t- Grain shape: {settings['grainShape']}",
        "",
        "AND OUTPUTS:",
    ]

    # Describe best design
    for key in varKeys:
        label, scale, unit = varLabels[key]
        lines.append(f"\t- {label}: {bestEngine[key] * scale}{unit}")

    # Save file
    with open(fileName, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    # Build settings from motor and optimizer data
    settings = copy.deepcopy(settingsMotor.settings)
    settings.update(copy.deepcopy(settingsOptimizer.optSettings))
    grainShape = settings["grainShape"]

    # Choose number of parallel workers
    settings["nCores"] = min(multiprocessing.cpu_count() // 2, settings["nCoresMax"])

    # Build bounds and keep a copy of each one ('B' keys) for mutation clipping
    optVars = {}
    varKeys = list(settingsOptimizer.optVarsBounds[grainShape])
    for key in varKeys:
        optVars[key] = np.array(settingsOptimizer.optVarsBounds[grainShape][key])
        optVars[key + "B"] = optVars[key]

    # Load the genetic algorithm of the grain shape
    if grainShape == "cig":
        from src.optimizerFcsCig import geneticAlgorithm
    elif grainShape == "cyl":
        from src.optimizerFcsCyl import geneticAlgorithm
    else:
        from src.optimizerFcsEndBurn import geneticAlgorithm

    # Run the optimization
    bestEngine = geneticAlgorithm(settings, optVars)

    # Create run folder in results with date, time and grain shape
    dateTime = datetime.datetime.now().strftime("%Y%m%d%H%M")
    runName = "opt" + dateTime + grainShape[0].upper() + grainShape[1:]
    runDir = os.path.join(repoDir, "results", runName)
    os.makedirs(runDir, exist_ok=True)

    # Copy the settings used
    shutil.copy(os.path.join(repoDir, "settingsMotor.py"), runDir)
    shutil.copy(os.path.join(repoDir, "settingsOptimizer.py"), runDir)

    # Save report
    writeOptReport(settings, bestEngine, varKeys, os.path.join(runDir, "report.txt"))
    print(f"[INFO] Results saved in {runDir}")
