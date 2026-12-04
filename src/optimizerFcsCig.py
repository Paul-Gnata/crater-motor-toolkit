"""Genetic algorithm for the cigarette grain (rpe, Lp, Pc0); known broken, see README."""
import random as rnd

import matplotlib.pyplot as plt
import numpy as np
from prettytable import PrettyTable

from src.solidRocketEngineFcs import engineSim

# Set plot defaults
plt.rcParams["font.family"] = "Palatino Linotype"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 14
plt.rc("lines", linewidth=1.5)


def fitnessFunction(settings: dict, optVars: dict) -> float:
    """Return fitness [-] from engine mass, impulse deviation and T/W; returns None if the design fails."""
    # Extract settings
    w = settings["w"]
    mRkt = settings["mRkt"]
    ItotTarget = settings["ItotTarget"]
    targetTW = settings["targetTW"]

    # Simulate engine
    try:
        chamber, nzl, perfo = engineSim(settings, optVars)
    except Exception:
        return

    # Evaluate engine mass
    mEng = nzl["mNzl"] + chamber["mCh"] + chamber["mLin"]

    # Evaluate thrust to weight ratio
    TW = np.max(perfo["T"]) / (mRkt * settings["g0"])

    # Evaluate weighted objective
    Itot = perfo["Itot"]
    fit = w[0] * mEng / mRkt + w[1] * np.abs(Itot - ItotTarget) / ItotTarget + targetTW / TW

    return fit


def initialPopFunction(settings: dict, optVars: dict) -> list:
    """Return popSize random individuals (rpe [m], Lp [m], Pc0 [bar]) within bounds."""
    # Extract population size and bounds
    size = settings["popSize"]
    rpe = optVars["rpe"]
    Lp = optVars["Lp"]
    Pc0 = optVars["Pc0"]

    pop = []
    for _ in range(size):
        # Draw one individual
        ind = (np.round(rnd.uniform(rpe[0], rpe[1]), 3),
               np.round(rnd.uniform(Lp[0], Lp[1]), 3),
               np.round(rnd.uniform(Pc0[0], Pc0[1])))
        pop.append(ind)

    return pop


def selectionFunction(pop: list, fitns: np.ndarray, tournamentSize: int = 3) -> list:
    """Return len(pop) tournament winners (highest fitness, see README)."""
    best = []
    for _ in range(len(pop)):
        # Pick the winner of a random tournament
        tournament = rnd.sample(list(zip(pop, fitns)), tournamentSize)
        winner = max(tournament, key=lambda item: item[1])[0]
        best.append(winner)

    return best


def crossOverFunction(parents: np.ndarray) -> np.ndarray:
    """Return two children from blend crossover of two parents."""
    # Blend parents with a random weight
    alpha = rnd.random()
    parent1 = np.asarray(parents[0], dtype=float)
    parent2 = np.asarray(parents[1], dtype=float)
    child1 = alpha * parent1 + (1 - alpha) * parent2
    child2 = alpha * parent2 + (1 - alpha) * parent1

    # Round geometry to mm and pressure to bar
    for child in [child1, child2]:
        child[:2] = np.round(child[:2], 3)
        child[2] = np.round(child[2])

    return np.array([child1, child2])


def mutationFunction(ind: np.ndarray, settings: dict, optVars: dict) -> tuple:
    """Return the individual with random relative mutations, clipped to bounds."""
    # Extract bounds
    rpB = optVars["rpB"]
    LpB = optVars["LpB"]
    Pc0B = optVars["Pc0B"]
    LB = np.array([rpB[0], LpB[0], Pc0B[0]])
    UB = np.array([rpB[1], LpB[1], Pc0B[1]])

    ind = list(ind)
    mutationRate = settings["mutationRate"]

    for i in range(len(ind)):
        if rnd.random() < mutationRate:
            # Increase the variable by a random fraction
            mutationAmount = rnd.uniform(0, 1)
            ind[i] += mutationAmount * ind[i]

            # Round geometry to mm and pressure to bar
            if i == 0 or i == 1:
                ind[i] = np.round(ind[i], 3)
            else:
                ind[i] = np.round(ind[i])

            # Clip to bounds
            ind[i] = max(min(ind[i], UB[i]), LB[i])

    return tuple(ind)


def geneticAlgorithm(settings: dict, optVars: dict) -> dict:
    """Run the genetic algorithm and return optVars set to the best design."""
    # Build initial population
    pop = initialPopFunction(settings, optVars)

    # Prepare plots and summary table
    fig, axs = plt.subplots(3, 1, figsize=(12, 18))
    bestPerformers = []
    allPopulations = []
    table = PrettyTable()
    table.field_names = ["Gen", "rpe, mm", "Lp, mm", "Pc0, bar", "Itot, Ns", "Fitness"]
    gens = settings["gens"]

    for gen in range(gens):
        # Evaluate fitness of each individual
        fitns = []
        for ind in pop:
            optVars["rpe"] = ind[0]
            optVars["Lp"] = ind[1]
            optVars["Pc0"] = ind[2]
            fitns = np.append(fitns, fitnessFunction(settings, optVars))

        # Store best individual of the generation
        bestInd = pop[np.argmin(fitns)]
        bestFit = fitns[np.argmin(fitns)]
        bestPerformers.append((bestInd, bestFit))
        allPopulations.append(pop[:])

        # Simulate best design and update table
        optVars["rpe"] = bestInd[0]
        optVars["Lp"] = bestInd[1]
        optVars["Pc0"] = bestInd[2]
        _, _, perfo = engineSim(settings, optVars)
        table.add_row([gen + 1, bestInd[0] * 1e3, bestInd[1] * 1e3, bestInd[2], np.round(perfo["Itot"], 1), np.round(bestFit, 6)])

        # Select parents
        bestPop = selectionFunction(pop, fitns)

        # Build next generation with crossover and mutation
        nextPop = []
        for i in range(0, len(bestPop), 2):
            children = crossOverFunction(np.array([bestPop[i], bestPop[i + 1]]))
            nextPop.append(mutationFunction(children[0], settings, optVars))
            nextPop.append(mutationFunction(children[1], settings, optVars))

        # Keep best individual
        nextPop[0] = bestInd
        pop = nextPop

    # Print summary table
    print(table)

    # Re-evaluate final population, leaving optVars on its last individual (see README)
    finalPop = allPopulations[-1]
    for ind in finalPop:
        optVars["rpe"] = ind[0]
        optVars["Lp"] = ind[1]
        optVars["Pc0"] = ind[2]
        fitnessFunction(settings, optVars)

    # Plot variables of the final population
    bestIdx = finalPop.index(bestInd)
    axs[0].scatter(range(len(finalPop)), [ind[0] * 1e3 for ind in finalPop], color="blue", label="rpe")
    axs[0].scatter([bestIdx], [bestInd[0] * 1e3], color="cyan", s=100, label="Best Individual rpe")
    axs[0].set_ylabel("rpe, $mm$", color="blue")
    axs[1].scatter(range(len(finalPop)), [ind[1] * 1e3 for ind in finalPop], color="green", label="Lp")
    axs[1].scatter([bestIdx], [bestInd[1] * 1e3], color="magenta", s=100, label="Best Individual Lp")
    axs[1].set_ylabel("Lp, $mm$", color="green")
    axs[2].scatter(range(len(finalPop)), [ind[2] for ind in finalPop], color="red", label="Pc0")
    axs[2].scatter([bestIdx], [bestInd[2]], color="yellow", s=100, label="Best Individual Pc0")
    axs[2].set_ylabel("Pc0, $bar$", color="red")
    axs[2].set_xlabel("Individual Index, $-$")
    axs[0].set_title(f"Final Generation ({gens}) Population Solutions")
    plt.show()

    return optVars
