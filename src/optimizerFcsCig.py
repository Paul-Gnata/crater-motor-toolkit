import random as rnd
import numpy as np
import matplotlib.pyplot as plt
from prettytable import PrettyTable
from src.solidRocketEngineFcs import *
from utils.visualize.dynamic import ga_dynamic_single

# Changing plot default settings
plt.rcParams["font.family"] = "Palatino Linotype"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 14
plt.rc('lines', linewidth = 1.5)

def fitnessFunction(settings, optVars):
    '''
    Fitness function is a combination of engine weight and total impulse deviation.
    '''
    # Extract settings
    w          = settings['w']
    mRkt       = settings['mRkt']
    ItotTarget = settings['ItotTarget']
    targetTW   = settings['targetTW']

    # Size the engine of current population item
    try:
        chamber, nzl, perfo = engineSim(settings, optVars)
    except:
        fit = inf
        return
        

    # Extract nozzle parameters
    mNzl = nzl['mNzl']

    # Extract chamber parameters
    mCh  = chamber['mCh']
    mLin = chamber['mLin']

    # Compute total engine mass
    mEng = mNzl + mCh + mLin

    # Compute T/W ratio
    TW = np.max(perfo['T'])/(mRkt*settings['g0'])

    # Extract engine performance parameters
    Itot = perfo['Itot']
    
    # Define objective function
    fit = w[0]*mEng/mRkt + w[1]*np.abs(Itot - ItotTarget)/ItotTarget + targetTW/TW

    return fit


def initialPopFunction(settings, optVars):
    '''
    Defines a population of individual within the required parameter boundaries.
    '''
    # Extract settings
    size = settings['popSize']

    # Extract optimization variables
    rpe = optVars['rpe']
    Lp  = optVars['Lp']
    Pc0 = optVars['Pc0']
    
    pop = []

    for _ in range(size):
        # Define individual
        ind = (np.round(rnd.uniform(rpe[0], rpe[1]), 3),
               np.round(rnd.uniform(Lp[0], Lp[1]), 3),
               np.round(rnd.uniform(Pc0[0], Pc0[1])))

        # Insert individual in population
        pop.append(ind)

    return pop


def selectionFunction(pop, fitns, tournamentSize=3):
    '''
    Select which are the best individuals in the population that can reproduce themselves.
    '''
    best = []

    for _ in range(len(pop)):
        # Set-up the tournament to check which is the winner
        tournament = rnd.sample(list(zip(pop, fitns)), tournamentSize)

        # Winner is the one that obtains maximum score
        winner = max(tournament, key=lambda x: x[1])[0]

        # Append the winner in the hall-of-fame
        best.append(winner)

    return best


def crossOverFunction(parents):
    '''
    Perform crossover to create new solutions based on existing ones.
    '''
    # Introduce randomness
    alpha  = rnd.random()

    # Give birth to two children
    child1 = np.asarray(tuple(alpha*p1 + (1-alpha)*p2 for p1, p2 in zip(parents[0], parents[1])))
    child2 = np.asarray(tuple(alpha*p2 + (1-alpha)*p1 for p1, p2 in zip(parents[0], parents[1])))

    # Round children specs
    child1[0] = np.round(child1[0], 3)
    child1[1] = np.round(child1[1], 3)
    child1[2] = np.round(child1[2])

    child2[0] = np.round(child2[0], 3)
    child2[1] = np.round(child2[1], 3)
    child2[2] = np.round(child2[2])

    # Append the new-gen individuals
    children = np.array([child1 , child2])

    return children


def mutationFunction(ind, settings, optVars):
    '''
    Perform mutation to introduce randomness to subsequent generations. This allows to make sure that there is enough diversity in each generation.
    '''
    # Extract settings parameters
    rpB  = optVars['rpB']
    LpB  = optVars['LpB']
    Pc0B = optVars['Pc0B']

    # Define bounds
    LB = np.array([rpB[0] , LpB[0] , Pc0B[0]])
    UB = np.array([rpB[1] , LpB[1] , Pc0B[1]])

    # Make ind as a list
    ind = list(ind)

    # Extract parameters
    mutationRate = settings['mutationRate']

    for i in range(len(ind)):
        if rnd.random() < mutationRate:
            mutationAmount = rnd.uniform(0,1)
            ind[i] += mutationAmount*ind[i]

            if i == 0 or i == 1:
                ind[i] = np.round(ind[i], 3)
            else:
                ind[i] = np.round(ind[i])

            # Ensure that the individual stays within bounds
            ind[i] = max(min(ind[i], UB[i]), LB[i])
            
    return tuple(ind)


def geneticAlgorithm(settings, optVars):
    '''
    Runs the genetic algorithm to optimize a solid rocket engine. Optimization variables are: external radius, length and chamber initial pressure.
    '''
    # Define the initial population
    pop = initialPopFunction(settings, optVars)        

    # Prepare plots
    fig, axs = plt.subplots(3, 1, figsize=(12, 18))
    bestPerformers = []
    allPopulations = []

    # Prepare tables
    table = PrettyTable()
    table.field_names = ['Gen', 'rpe, mm', 'Lp, mm', 'Pc0, bar', 'Itot, Ns', 'Fitness']

    # Extract number of generations
    gens = settings['gens']

    for gen in range(gens):
        fitns = []
        for ind in pop:
            # Overwrite the optimization variables
            optVars['rpe']  = ind[0]
            optVars['Lp']  = ind[1]
            optVars['Pc0'] = ind[2]

            fitns = np.append(fitns, fitnessFunction(settings, optVars))

        # Compute average fitness
        avgFit = np.mean(fitns)

        # Store best performes of the current generation
        bestInd = pop[np.argmin(fitns)]
        bestFit = fitns[np.argmin(fitns)]

        # Dynamic GA plot over gens
        animation = ga_dynamic_single(avgFit, bestFit)

        # Append best performer of current gen
        bestPerformers.append((bestInd, bestFit))
        allPopulations.append(pop[:])

        # Compute best engine specs
        optVars['rpe']  = bestInd[0]
        optVars['Lp']  = bestInd[1]
        optVars['Pc0'] = bestInd[2]
        _, _, perfo = engineSim(settings, optVars)

        # Update table row
        table.add_row([gen + 1, bestInd[0]*1e3, bestInd[1]*1e3, bestInd[2], np.round(perfo['Itot'], 1), np.round(bestFit, 6)])

        # Select best ind to next-gen
        bestPop = selectionFunction(pop, fitns)

        # Define new population
        nextPop = []
        for i in range(0, len(bestPop), 2):
            parents = np.array([bestPop[i] , bestPop[i+1]])

            children = crossOverFunction(parents)

            nextPop.append(mutationFunction(children[0], settings, optVars))
            nextPop.append(mutationFunction(children[1], settings, optVars))

        # Replace the old population with new one
        nextPop[0] = bestInd
        pop = nextPop

    # Print the table
    print(table)

    # Plot the population of one generation (last one)
    finalPop = allPopulations[-1]
    for ind in finalPop:
        optVars['rpe']  = ind[0]
        optVars['Lp']  = ind[1]
        optVars['Pc0'] = ind[2]
        finalFitns = fitnessFunction(settings, optVars)

    axs[0].scatter(range(len(finalPop)), [ind[0]*1e3 for ind in finalPop], color='blue', label='rpe')
    axs[0].scatter([finalPop.index(bestInd)], [bestInd[0]*1e3], color='cyan', s=100, label='Best Individual rpe')
    axs[0].set_ylabel('rpe, $mm$', color='blue')
    
    axs[1].scatter(range(len(finalPop)), [ind[1]*1e3 for ind in finalPop], color='green', label='Lp')
    axs[1].scatter([finalPop.index(bestInd)], [bestInd[1]*1e3], color='magenta', s=100, label='Best Individual Lp')
    axs[1].set_ylabel('Lp, $mm$', color='green')
    
    axs[2].scatter(range(len(finalPop)), [ind[2] for ind in finalPop], color='red', label='Pc0')
    axs[2].scatter([finalPop.index(bestInd)], [bestInd[2]], color='yellow', s=100, label='Best Individual Pc0')
    axs[2].set_ylabel('Pc0, $bar$', color='red')
    axs[2].set_xlabel('Individual Index, $-$')
    
    axs[0].set_title(f'Final Generation ({gens}) Population Solutions')

    plt.show()

    return optVars


    
