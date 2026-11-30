import random as rnd
import numpy as np
from joblib import Parallel, delayed
from IPython.display import clear_output
import matplotlib.pyplot as plt
from prettytable import PrettyTable
from tqdm import tqdm
from src.solidRocketEngineFcs import *  # Ensure that this supports endBurn simulation

# Plot settings
plt.rcParams["font.family"] = "Palatino Linotype"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 14
plt.rc('lines', linewidth=1.5)

# Fitness Function for End Burn
def fitnessFunction(settings, optVars):
    w = settings['w']
    mRkt = settings['mRkt']
    ItotTarget = settings['ItotTarget']
    targetTW = settings['targetTW']
    minTime = settings['tOpt']

    try:
        chamber, nzl, perfo = engineSim(settings, optVars)
    except:
        return 1e9

    try:
        mEng = nzl['mNzl'] + chamber['mCh'] + chamber['mLin'] + chamber.get('mProp', 0)
        TW = np.max(perfo['T']) / ((mRkt + mEng) * settings['g0'])

        if np.min(perfo['T']) / (mRkt * settings['g0']) < 1:
            return 1e9

        finalTime = perfo['t'][-1]
        Itot = perfo['Itot']

        fit = w[0] * (mRkt + mEng) / mRkt + \
              w[1] * np.abs(Itot - ItotTarget) / ItotTarget + \
              w[2] * (targetTW - TW) / targetTW + \
              w[3] * (minTime - finalTime) / minTime

        return fit

    except Exception as e:
        print(f"[ERROR] Post-processing error: {e}")
        return 1e9

# Initial Population
def initialPopFunction(settings, optVars):
    size = settings['popSize']
    pop = []
    for _ in range(size):
        ind = []
        for key in ['rpe', 'rpi', 'Lp', 'LpH', 'Pc0']:  # Added 'LpH'
            bounds = optVars[key]
            val = rnd.uniform(bounds[0], bounds[1])
            val = np.round(val, 3 if key != 'Pc0' else 0)
            ind.append(val)

        if ind[1] >= ind[0]:  # Ensure rpi < rpe
            ind[1] = 0.9 * ind[0]
            ind[1] = np.round(ind[1], 3)
            
        if ind[3] > ind[2]:  # Ensure LpH ≤ Lp
            ind[3] = 0.9 * ind[2]
            ind[3] = np.round(ind[3], 3)

        pop.append(tuple(ind))
    return pop

# Selection
def selectionFunction(pop, fitns, tournamentSize=10):
    best = []
    for _ in range(len(pop)):
        tournament = rnd.sample(list(zip(pop, fitns)), tournamentSize)
        winner = min(tournament, key=lambda x: x[1])[0]
        best.append(winner)
    return best

# Crossover
def crossOverFunction(parents):
    alpha = rnd.random()
    child1 = np.asarray([alpha*p1 + (1-alpha)*p2 for p1, p2 in zip(parents[0], parents[1])])
    child2 = np.asarray([alpha*p2 + (1-alpha)*p1 for p1, p2 in zip(parents[0], parents[1])])

    for child in [child1, child2]:
        for i in range(4):
            child[i] = np.round(child[i], 3)
        child[4] = np.round(child[4])

    return np.array([child1, child2])

# Mutation
def mutationFunction(ind, settings, optVars):
    bounds_dict = {
        'rpe': optVars['rpeB'],
        'rpi': optVars['rpiB'],
        'Lp': optVars['LpB'],
        'LpH': optVars['LpHB'],  # Added bounds for LpH
        'Pc0': optVars['Pc0B']
    }

    keys = ['rpe', 'rpi', 'Lp', 'LpH', 'Pc0']  # Added LpH
    LB = np.array([bounds_dict[k][0] for k in keys])
    UB = np.array([bounds_dict[k][1] for k in keys])

    ind = list(ind)
    mutationRate = settings['mutationRate']

    for i in range(len(ind)):
        if rnd.random() < mutationRate:
            mutationAmount = rnd.uniform(-0.5, 0.5)
            if i in [0, 1, 2, 3]:
                ind[i] += mutationAmount * ind[i]
                ind[i] = np.round(ind[i], 3)
            else:
                ind[i] += abs(mutationAmount) * ind[i]
                ind[i] = np.round(ind[i])
            ind[i] = max(min(ind[i], UB[i]), LB[i])

    if ind[1] >= ind[0]:
        ind[1] = np.round(0.9 * ind[0], 3)
        
    if ind[3] > ind[2]:  # Ensure LpH ≤ Lp
        ind[3] = np.round(0.9 * ind[2], 3)


    return tuple(ind)

# Processing one individual
def process(ind, settings, baseOptVars):
    optVars = baseOptVars.copy()
    optVars['rpe'] = ind[0]
    optVars['rpi'] = ind[1]
    optVars['Lp'] = ind[2]
    optVars['LpH'] = ind[3]  # Added LpH
    optVars['Pc0'] = ind[4]
    return fitnessFunction(settings, optVars)

# Genetic Algorithm Main Loop
def geneticAlgorithm(settings, optVars):
    pop = initialPopFunction(settings, optVars)
    genArray, avgFitArray, bestFitArray = [], [], []
    bestPerformers, allPopulations = [], []

    table = PrettyTable()
    table.field_names = ['Gen', 'rpe, mm', 'rpi, mm', 'Lp, mm', 'LpH, mm', 'Pc0, bar', 'Itot, Ns', 'Fitness']

    for gen in tqdm(range(settings['gens']), desc="Evolving"):
        fitns = np.array(Parallel(n_jobs=settings['nCores'], backend="loky")(
            delayed(process)(ind, settings, optVars) for ind in pop
        ))

        bestInd = pop[np.argmin(fitns)]
        bestFit = np.min(fitns)
        avgFit = np.mean(fitns[fitns < 1e5]) if np.any(fitns < 1e5) else 1e9

        genArray.append(gen + 1)
        avgFitArray.append(avgFit)
        bestFitArray.append(bestFit)
        bestPerformers.append((bestInd, bestFit))
        allPopulations.append(pop[:])

        optVars['rpe'], optVars['rpi'], optVars['Lp'], optVars['LpH'], optVars['Pc0'] = bestInd
        try:
            _, _, perfo = engineSim(settings, optVars)
            Itot = perfo.get('Itot', 0)
        except Exception as e:
            Itot = 0
            print(f"[ERROR] Simulation failure in generation {gen+1}: {e}")
            continue

        row = [
            gen + 1,
            round(bestInd[0] * 1e3, 2),
            round(bestInd[1] * 1e3, 2),
            round(bestInd[2] * 1e3, 2),
            round(bestInd[3] * 1e3, 2),  # Added LpH value
            int(bestInd[4]),
            round(Itot, 1),
            round(bestFit, 6)
        ]
        table.add_row(row)

        clear_output(wait=True)
        print(table)

        # Evolve to next generation
        bestPop = selectionFunction(pop, fitns)
        nextPop = []

        for i in range(0, len(bestPop), 2):
            if i + 1 >= len(bestPop):
                break
            parents = [bestPop[i], bestPop[i + 1]]
            children = crossOverFunction(parents)
            nextPop.append(mutationFunction(children[0], settings, optVars))
            nextPop.append(mutationFunction(children[1], settings, optVars))

        nextPop[0] = bestInd  # Elitism
        pop = nextPop[:settings['popSize']]

        print(f"[INFO] Generation {gen+1} completed.")

    # Plot fitness history
    plt.figure()
    plt.plot(genArray, avgFitArray, 'o-', label='Avg Fitness')
    plt.plot(genArray, bestFitArray, 'o-', label='Best Fitness')
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.legend()
    plt.grid(True)
    plt.title('Fitness Over Generations')
    plt.show()

    return optVars
