import random as rnd
import numpy as np
import matplotlib.pyplot as plt
from prettytable import PrettyTable

def fitnessFunction(settings, nzl, chamber, perfo):
    '''
    Fitness function is a combination of engine weight and total impulse deviation.
    '''
    # Extract settings
    w          = settings['w']
    mRkt       = settings['mRkt']
    ItotTarget = settings['ItotTarget']

    # Extract nozzle parameters
    mNzl = nzl['mNzl']

    # Extract chamber parameters
    mCh = chamber['mCh']

    # Extract engine performance parameters
    Itot = perfo['Itot']
    
    # Define objective function
    fit = w[0]*m/mRkt + w[1]*np.abs(Itot - ItotTarget)/ItotTarget

    return fit


def initialPopFunction(setting, optVars):
    '''
    Defines a population of individual within the required parameter boundaries.
    '''
    # Extract settings
    size = settings['popSize']

    # Extract optimization variables
    rp  = optVars['rp']
    Lp  = optVars['Lp']
    Pc0 = optVars['Pc0']
    
    pop = []

    for _ in range(size):
        # Define individual
        ind = (rnd.uniform(rp[0], rp[1]),
               rnd.uniform(Lp[0], Lp[1]),
               rnd.uniform(Pc0[0], Pc0[1]))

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
    children = []

    # Introduce randomness
    alpha  = rnd.random()

    # Give birth to two children
    child1 = tuple(alpha*p1 + (1-alpha)*p2 for p1, p2 in zip(parents))
    child2 = tuple(alpha*p2 + (1-alpha)*p1 for p1, p2 in zip(parents))

    # Append the new-gen individuals
    children.append(child1, child2)

    return children


##def mutationFunction(ind, mutationRate, re, L, Pc0):
##    '''
##    Perform mutation to introduce randomness to subsequent generations. This allows to make sure that there is enough diversity in each generation.
##    '''
##
##    ind = list(ind)
##
##    for i in range(len(ind)):
##        if rnd.random() < mutationRate:
##            mutationAmount = rnd.uniform(-1,1)
##            ind[i] += mutationAmount
##
##            # Ensure that the individual stays within bounds
##            ind[i] = max(min(


def geneticAlgorithm(settings, optVars, gens):
    '''
    Runs the genetic algorithm to optimize a solid rocket engine. Optimization variables are: external radius, length and chamber initial pressure.
    '''
    # Define the initial population
    pop = initialPopFunction(settings, optVars)
    breakpoint()

    # Size the engine for each individual of the population
    engineParam = engineSizing()

    # Prepare plots
    fig, axs = plt.subplots(3, 1, figsize=(12, 18))
    bestPerformers = []
    allPopulations = []

    # Prepare tables
    table = PrettyTable()
    table.field_names = ['Gen', 're', 'L', 'Pc0', 'Fitness']

    for gen in range(gens):
        fitns = [fitnessFunction(w, ) for ind in pop]

        # Store best performes of the current generation
        bestInd = max(population, key=fitnessFunction)
        bestFit = fitnessFunction(bestInd)







    
