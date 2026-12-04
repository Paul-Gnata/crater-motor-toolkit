"""Simulate the design point of settingsSimulator and save report, motor file and plots."""
import copy
import datetime
import json
import os
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np

# Make repository modules importable when run with F5 from any folder
repoDir = os.path.dirname(os.path.abspath(__file__))
if repoDir not in sys.path:
    sys.path.insert(0, repoDir)

import settingsMotor  # noqa: E402
import settingsSimulator  # noqa: E402
from src.solidRocketEngineFcs import engineSim  # noqa: E402


def gridMinor() -> None:
    """Draw major and minor grid on the current axes."""
    # Draw grids
    plt.grid(which="major", color="#DDDDDD", linewidth=0.8)
    plt.grid(which="minor", color="#EEEEEE", linestyle=":", linewidth=0.5)
    plt.minorticks_on()


def writeMotorJson(perfo: dict, fileName: str) -> None:
    """Write thrust [N] and mass properties [m, kg, kg m^2] over time [s] to a JSON motor file."""
    # Build rows as native Python floats
    thrustData = [[float(ti), float(Ti)] for ti, Ti in zip(perfo["t"], perfo["T"])]
    massData = [
        [float(ti), float(xc), float(m), float(ixx), float(iyy), float(izz)]
        for ti, xc, m, ixx, iyy, izz in zip(perfo["t"], perfo["xcg"], perfo["mass"], perfo["Ixx"], perfo["Iyy"], perfo["Izz"])
    ]

    # Save file with the key names expected by the trajectory tool
    with open(fileName, "w") as file:
        json.dump({"thrust": thrustData, "t_xcg_mass_ixx_iyy_izz": massData}, file, indent=2)


def writeTextReport(settings: dict, optVars: dict, nzl: dict, perfo: dict, fileName: str) -> None:
    """Write a text summary of grain, nozzle and performance (lengths in mm, pressure in bar)."""
    # Describe grain by shape
    grainShape = settings["grainShape"]
    lines = ["SIMULATED ENGINE RESULTS:", "ENGINE OUTPUTS:", f"\t- Outer grain diameter: {optVars['rpe'] * 2e3:.1f}mm"]
    if grainShape in ("cyl", "endBurn"):
        lines.append(f"\t- Inner port diameter: {optVars['rpi'] * 2e3:.1f}mm")
    lines.append(f"\t- Total grain length: {optVars['Lp'] * 1e3:.1f}mm")
    if grainShape == "endBurn":
        lines.append(f"\t- Inner hole depth: {optVars['LpH'] * 1e3:.1f}mm")
    lines.append(f"\t- Initial chamber pressure: {optVars['Pc0']}bar")

    # Describe nozzle
    lines += [
        "",
        "NOZZLE OUTPUTS:",
        f"\t- Inner convergent diameter: {nzl['rc'] * 2e3:.1f}mm",
        f"\t- Inner throat diameter: {nzl['rt'] * 2e3:.2f}mm",
        f"\t- Inner divergent diameter: {nzl['re'] * 2e3:.1f}mm",
        f"\t- Nozzle total length: {nzl['Lnzl'] * 1e3:.1f}mm",
        f"\t- Convergent angle (wrt centerline): {np.degrees(settings['thConv']):.0f}°",
        f"\t- Divergent angle (wrt centerline): {np.degrees(settings['thDiv']):.0f}°",
    ]

    # Describe performance
    lines += [
        "",
        "PERFO OUTPUTS:",
        f"\t- Total impulse: {perfo['Itot']:.1f}Ns",
        f"\t- Max chamber pressure: {np.max(perfo['Pc']):.1f}bar",
        f"\t- Initial thrust: {perfo['T'][0]:.0f}N",
        f"\t- Burning time: {perfo['t'][-1]:.1f}s",
    ]

    # Save file
    with open(fileName, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def plotHistory(t: np.ndarray, y: np.ndarray, title: str, yLabel: str) -> None:
    """Plot one time history in a new figure."""
    # Draw curve
    plt.figure()
    plt.plot(t, y)
    plt.title(title)
    plt.xlabel("Time, $s$")
    plt.ylabel(yLabel)
    gridMinor()


if __name__ == "__main__":
    # Set plot defaults
    plt.rcParams["font.family"] = "Palatino Linotype"
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["font.size"] = 14
    plt.rc("lines", linewidth=1.5)

    # Build settings and design variables
    settings = copy.deepcopy(settingsMotor.settings)
    settings["grainShape"] = settingsSimulator.simGrainShape
    optVars = dict(settingsSimulator.simVars)

    # Run the simulation
    chamber, nzl, perfo = engineSim(settings, optVars)

    # Create run folder in results with date, time and grain shape
    dateTime = datetime.datetime.now().strftime("%Y%m%d%H%M")
    runName = "sim" + dateTime + settings["grainShape"][0].upper() + settings["grainShape"][1:]
    runDir = os.path.join(repoDir, "results", runName)
    os.makedirs(runDir, exist_ok=True)

    # Copy the settings used
    shutil.copy(os.path.join(repoDir, "settingsMotor.py"), runDir)
    shutil.copy(os.path.join(repoDir, "settingsSimulator.py"), runDir)

    # Save report and motor file
    writeTextReport(settings, optVars, nzl, perfo, os.path.join(runDir, "report.txt"))
    writeMotorJson(perfo, os.path.join(runDir, "motor.json"))

    # Plot results
    plotHistory(perfo["t"], perfo["Pc"], "Chamber Pressure vs Time", "Pressure, $bar$")
    plotHistory(perfo["t"], perfo["T"], "Thrust vs Time", "Thrust, $N$")
    plotHistory(perfo["t"], perfo["Pe"], "Exhaust Pressure vs Time", "Pressure, $bar$")
    plt.show()

    print(f"[INFO] Results saved in {runDir}")
