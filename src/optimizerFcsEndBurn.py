"""Genetic algorithm for the cigarette plus port grain (rpe, rpi, Lp, LpH, Pc0)."""
import random as rnd

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output
from joblib import Parallel, delayed
from prettytable import PrettyTable
from tqdm import tqdm

from src.solidRocketEngineFcs import engineSim

# Set plot defaults
plt.rcParams["font.family"] = "Palatino Linotype"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 14
plt.rc("lines", linewidth=1.5)

# Define order of design variables in an individual
varKeys = ["rpe", "rpi", "Lp", "LpH", "Pc0"]


def fitnessFunction(settings: dict, optVars: dict) -> float:
    """Return fitness [-] (lower is better) of one design; 1e9 if the design fails."""
    # Extract settings
    w = settings["w"]
    mRkt = settings["mRkt"]
    ItotTarget = settings["ItotTarget"]
    targetTW = settings["targetTW"]
    minTime = settings["tOpt"]

    # Simulate engine
    try:
        chamber, nzl, perfo = engineSim(settings, optVars)
    except Exception:
        return 1e9

    try:
        # Evaluate loaded engine mass and thrust to weight ratio
        mEng = nzl["mNzl"] + chamber["mCh"] + chamber["mLin"] + chamber["mProp"][0]
        TW = np.max(perfo["T"]) / ((mRkt + mEng) * settings["g0"])

        # Reject designs whose minimum thrust does not lift the rocket
        if np.min(perfo["T"]) / (mRkt * settings["g0"]) < 1:
            return 1e9

        # Evaluate weighted objective
        finalTime = perfo["t"][-1]
        Itot = perfo["Itot"]
        fit = (w[0] * (mRkt + mEng) / mRkt
               + w[1] * np.abs(Itot - ItotTarget) / ItotTarget
               + w[2] * (targetTW - TW) / targetTW
               + w[3] * (minTime - finalTime) / minTime)

        return fit

    except Exception as e:
        print(f"[ERROR] Post-processing error: {e}")
        return 1e9


def initialPopFunction(settings: dict, optVars: dict) -> list:
    """Return popSize random individuals (rpe, rpi, Lp, LpH [m], Pc0 [bar]) within bounds."""
    # Extract population size
    size = settings["popSize"]

    pop = []
    for _ in range(size):
        # Draw each variable within its bounds
        ind = []
        for key in varKeys:
            bounds = optVars[key]
            val = rnd.uniform(bounds[0], bounds[1])
            val = np.round(val, 3 if key != "Pc0" else 0)
            ind.append(val)

        # Keep port radius below outer radius
        if ind[1] >= ind[0]:
            ind[1] = np.round(0.9 * ind[0], 3)

        # Keep hole depth within grain length
        if ind[3] > ind[2]:
            ind[3] = np.round(0.9 * ind[2], 3)

        pop.append(tuple(ind))
    return pop


def selectionFunction(pop: list, fitns: np.ndarray, tournamentSize: int = 10) -> list:
    """Return len(pop) tournament winners (lowest fitness)."""
    best = []
    for _ in range(len(pop)):
        # Pick the best of a random tournament
        tournament = rnd.sample(list(zip(pop, fitns)), tournamentSize)
        winner = min(tournament, key=lambda item: item[1])[0]
        best.append(winner)
    return best


def crossOverFunction(parents: list) -> np.ndarray:
    """Return two children from blend crossover of two parents."""
    # Blend parents with a random weight
    alpha = rnd.random()
    parent1 = np.asarray(parents[0], dtype=float)
    parent2 = np.asarray(parents[1], dtype=float)
    child1 = alpha * parent1 + (1 - alpha) * parent2
    child2 = alpha * parent2 + (1 - alpha) * parent1

    # Round geometry to mm and pressure to bar
    for child in [child1, child2]:
        child[:4] = np.round(child[:4], 3)
        child[4] = np.round(child[4])

    return np.array([child1, child2])


def mutationFunction(ind: np.ndarray, settings: dict, optVars: dict) -> tuple:
    """Return the individual with random relative mutations, clipped to bounds."""
    # Extract bounds
    boundsDict = {
        "rpe": optVars["rpeB"],
        "rpi": optVars["rpiB"],
        "Lp": optVars["LpB"],
        "LpH": optVars["LpHB"],
        "Pc0": optVars["Pc0B"],
    }
    LB = np.array([boundsDict[key][0] for key in varKeys])
    UB = np.array([boundsDict[key][1] for key in varKeys])

    ind = list(ind)
    mutationRate = settings["mutationRate"]

    for i in range(len(ind)):
        if rnd.random() < mutationRate:
            # Mutate geometry up or down, pressure only up
            mutationAmount = rnd.uniform(-0.5, 0.5)
            if i in [0, 1, 2, 3]:
                ind[i] += mutationAmount * ind[i]
                ind[i] = np.round(ind[i], 3)
            else:
                ind[i] += abs(mutationAmount) * ind[i]
                ind[i] = np.round(ind[i])

            # Clip to bounds
            ind[i] = max(min(ind[i], UB[i]), LB[i])

    # Keep port radius below outer radius
    if ind[1] >= ind[0]:
        ind[1] = np.round(0.9 * ind[0], 3)

    # Keep hole depth within grain length
    if ind[3] > ind[2]:
        ind[3] = np.round(0.9 * ind[2], 3)

    return tuple(ind)


def process(ind: tuple, settings: dict, baseOptVars: dict) -> float:
    """Return fitness [-] of one individual; used by the parallel workers."""
    # Copy design variables of the individual
    optVars = baseOptVars.copy()
    for key, value in zip(varKeys, ind):
        optVars[key] = value
    return fitnessFunction(settings, optVars)


def geneticAlgorithm(settings: dict, optVars: dict) -> dict:
    """Run the genetic algorithm and return optVars set to the best design."""
    # Build initial population
    pop = initialPopFunction(settings, optVars)
    genArray, avgFitArray, bestFitArray = [], [], []
    bestPerformers, allPopulations = [], []

    # Prepare summary table
    table = PrettyTable()
    table.field_names = ["Gen", "rpe, mm", "rpi, mm", "Lp, mm", "LpH, mm", "Pc0, bar", "Itot, Ns", "Fitness"]

    for gen in tqdm(range(settings["gens"]), desc="Evolving"):
        # Evaluate fitness in parallel
        fitns = np.array(Parallel(n_jobs=settings["nCores"], backend="loky")(
            delayed(process)(ind, settings, optVars) for ind in pop
        ))

        # Store generation statistics
        bestInd = pop[np.argmin(fitns)]
        bestFit = np.min(fitns)
        avgFit = np.mean(fitns[fitns < 1e5]) if np.any(fitns < 1e5) else 1e9
        genArray.append(gen + 1)
        avgFitArray.append(avgFit)
        bestFitArray.append(bestFit)
        bestPerformers.append((bestInd, bestFit))
        allPopulations.append(pop[:])

        # Simulate best design of the generation
        optVars["rpe"], optVars["rpi"], optVars["Lp"], optVars["LpH"], optVars["Pc0"] = bestInd
        try:
            _, _, perfo = engineSim(settings, optVars)
            Itot = perfo.get("Itot", 0)
        except Exception as e:
            print(f"[ERROR] Simulation failure in generation {gen + 1}: {e}")
            continue

        # Print summary table
        table.add_row([gen + 1, round(bestInd[0] * 1e3, 2), round(bestInd[1] * 1e3, 2), round(bestInd[2] * 1e3, 2),
                       round(bestInd[3] * 1e3, 2), int(bestInd[4]), round(Itot, 1), round(bestFit, 6)])
        clear_output(wait=True)
        print(table)

        # Select parents
        bestPop = selectionFunction(pop, fitns)

        # Build next generation with crossover and mutation
        nextPop = []
        for i in range(0, len(bestPop), 2):
            if i + 1 >= len(bestPop):
                break
            children = crossOverFunction([bestPop[i], bestPop[i + 1]])
            nextPop.append(mutationFunction(children[0], settings, optVars))
            nextPop.append(mutationFunction(children[1], settings, optVars))

        # Keep best individual
        nextPop[0] = bestInd
        pop = nextPop[:settings["popSize"]]

        print(f"[INFO] Generation {gen + 1} completed.")

    # Plot fitness history
    plt.figure()
    plt.plot(genArray, avgFitArray, "o-", label="Avg Fitness")
    plt.plot(genArray, bestFitArray, "o-", label="Best Fitness")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.legend()
    plt.grid(True)
    plt.title("Fitness Over Generations")
    plt.show()

    return optVars
