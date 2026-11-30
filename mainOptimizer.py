import datetime
import sys
from settingsOptimizer import settings, optVars

# Saving datetime
dateTime = datetime.datetime.now().strftime("%Y%m%d%H%M_")

# Save results
filePath = 'opt_' + dateTime + settings['grainShape'] + '.txt'

# Ensuring proper multiprocessing handling
if __name__ == "__main__":

    # Run the genetic algorithm for different grain shapes
    if settings['grainShape'] == 'cig':
        from src.optimizerFcsCig import *
        bestEngine = geneticAlgorithm(settings, optVars)

        if bestEngine == 1:
            sys.exit()

        with open(filePath, 'w') as file:
            file.write("BEST ENGINE RESULTS, WITH INPUTS:\n" +
                       "\t- Population size: " + str(settings['popSize']) + "\n" +
                       "\t- Generations: " + str(settings['gens']) + "\n" +
                       "\t- Grain shape: " + str(settings['grainShape']) + "\n\n" +
                       "AND OUTPUTS:\n" +
                       "\t- Outer grain radius: " + str(bestEngine['rpe']*1e3) + "mm\n" +
                       "\t- Total grain length: " + str(bestEngine['Lp']*1e3) + "mm\n" +
                       "\t- Initial chamber pressure: " + str(bestEngine['Pc0']) + "bar")

    elif settings['grainShape'] == 'cyl':
        from src.optimizerFcsCyl import *
        bestEngine = geneticAlgorithm(settings, optVars)

        if bestEngine == 1:
            sys.exit()

        with open(filePath, 'w') as file:
            file.write("BEST ENGINE RESULTS, WITH INPUTS:\n" +
                       "\t- Population size: " + str(settings['popSize']) + "\n" +
                       "\t- Generations: " + str(settings['gens']) + "\n" +
                       "\t- Grain shape: " + str(settings['grainShape']) + "\n\n" +
                       "AND OUTPUTS:\n" +
                       "\t- Outer grain radius: " + str(bestEngine['rpe']*1e3) + "mm\n" +
                       "\t- Inner port radius: " + str(bestEngine['rpi']*1e3) + "mm\n" +
                       "\t- Total grain length: " + str(bestEngine['Lp']*1e3) + "mm\n" +
                       "\t- Initial chamber pressure: " + str(bestEngine['Pc0']) + "bar")

    else:
        from src.optimizerFcsEndBurn import *
        bestEngine = geneticAlgorithm(settings, optVars)

        if bestEngine == 1:
            sys.exit()

        with open(filePath, 'w') as file:
            file.write("BEST ENGINE RESULTS, WITH INPUTS:\n" +
                       "\t- Population size: " + str(settings['popSize']) + "\n" +
                       "\t- Generations: " + str(settings['gens']) + "\n" +
                       "\t- Grain shape: " + str(settings['grainShape']) + "\n\n" +
                       "AND OUTPUTS:\n" +
                       "\t- Outer grain radius: " + str(bestEngine['rpe']*1e3) + "mm\n" +
                       "\t- Inner port radius: " + str(bestEngine['rpi']*1e3) + "mm\n" +
                       "\t- Total grain length: " + str(bestEngine['Lp']*1e3) + "mm\n" +
                       "\t- Inner hole depth: " + str(bestEngine['LpH']*1e3) + "mm\n" +
                       "\t- Initial chamber pressure: " + str(bestEngine['Pc0']) + "bar")
