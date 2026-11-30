import numpy as np
import multiprocessing

settings = {}
optVars  = {}

# Combustion parameters
settings['Prop']  = 'KNSB'
settings['rhop']  = 1820
settings['OF']    = 1.85
settings['etacS'] = 0.9
settings['tMax']  = 10


# CEA parameters
settings['PcArray'] = np.linspace(5, 100, 191)
settings['OFarray'] = np.array([settings['OF']])


# Nozzle parameters
settings['thConv'] = 40*np.pi/180
settings['thDiv']  = 15*np.pi/180
settings['rhoNzl'] = 1400
settings['nzlMinThickness'] = 1.5e-3


# Engine parameters
settings['grainShape'] = 'cyl'                     # Choose between 'cig', 'cyl' or 'endBurn'
settings['conv2grainThickness'] = 2e-3
settings['nzlCoveredFraction'] = 0.4
settings['erosionRate'] = 0.5e-3
settings['thChamber'] = 2e-3
settings['thLiner']   = 3e-3
settings['LaddCh']    = 50e-3
settings['rhoCh']     = 1800
settings['rhoLin']    = 1400
settings['Pe']        = 1e5
settings['y0']        = 5e-3


# Environment parameters
settings['Patm'] = 1e5
settings['g0']   = 9.806


# Optimization parameters
settings['maxSimulationTime'] = 30
settings['w']    = np.array([0.2 , 1.5 , 0.2, 2])
settings['mRkt'] = 2
settings['ItotTarget'] = 300
settings['tOpt'] = 3
settings['targetTW'] = 7
settings['popSize'] = 1000
settings['gens'] = 6
settings['mutationRate'] = 0.2
settings['eliteCount']   = 2
settings['nCores'] = min(multiprocessing.cpu_count() // 2, 8)


# ODE solver options
settings['ivpSolver'] = 'BDF'
settings['relTol'] = 1e-3
settings['absTol'] = 1e-6


# Optimization variables
if settings['grainShape'] == 'cig':
    rpeLB = 12e-3
    rpeUB = 21e-3

    LpLB = 50e-3
    LpUB = 180e-3

    Pc0LB = 10
    Pc0UB = 25

    optVars['rpe']  = np.array([rpeLB , rpeUB])
    optVars['Lp']   = np.array([LpLB , LpUB])
    optVars['Pc0']  = np.array([Pc0LB , Pc0UB])
    optVars['rpeB']  = optVars['rpe']
    optVars['LpB']  = optVars['Lp']
    optVars['Pc0B'] = optVars['Pc0']

elif settings['grainShape'] == 'cyl':
    rpeLB = 15e-3
    rpeUB = 20e-3

    rpiLB = 3e-3
    rpiUB = 15e-3

    LpLB = 50e-3
    LpUB = 220e-3

    Pc0LB = 10
    Pc0UB = 45
    

    optVars['rpe']  = np.array([rpeLB , rpeUB])
    optVars['rpi']  = np.array([rpiLB , rpiUB])
    optVars['Lp']   = np.array([LpLB , LpUB])
    optVars['Pc0']  = np.array([Pc0LB , Pc0UB])
    optVars['rpeB']  = optVars['rpe']
    optVars['rpiB']  = optVars['rpi']
    optVars['LpB']  = optVars['Lp']
    optVars['Pc0B'] = optVars['Pc0']
    
else:
    rpeLB = 18e-3
    rpeUB = 21e-3

    rpiLB = 10e-3
    rpiUB = 16e-3
    
    LpHLB = 50e-3
    LpHUB = 170e-3

    LpLB = 150e-3
    LpUB = 220e-3

    Pc0LB = 20
    Pc0UB = 50

    optVars['rpe']  = np.array([rpeLB , rpeUB])
    optVars['rpi']  = np.array([rpiLB , rpiUB])
    optVars['Lp']   = np.array([LpLB , LpUB])
    optVars['LpH']  = np.array([LpHLB , LpHUB])
    optVars['Pc0']  = np.array([Pc0LB , Pc0UB])
    optVars['rpeB'] = optVars['rpe']
    optVars['rpiB'] = optVars['rpi']
    optVars['LpB']  = optVars['Lp']
    optVars['LpHB'] = optVars['LpH']
    optVars['Pc0B'] = optVars['Pc0']
    
