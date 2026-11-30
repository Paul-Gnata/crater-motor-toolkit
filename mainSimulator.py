from settingsOptimizer import settings, optVars
from src.solidRocketEngineFcs import *
import datetime
import matplotlib.pyplot as plt
import numpy as np
import json

def gridMinor():
    plt.grid(which='major', color='#DDDDDD', linewidth=0.8)
    plt.grid(which='minor', color='#EEEEEE', linestyle=':', linewidth=0.5)
    plt.minorticks_on()
    
def writeMotorJson(perfo, filename):
    # Convert to native Python lists (no NumPy types)
    thrustData = [
        [float(ti), float(Ti)]
        for ti, Ti in zip(perfo['t'], perfo['T'])
    ]

    tXcgMassInertiaData = [
        [float(ti), float(xc), float(m), float(ixx), float(iyy), float(izz)]
        for ti, xc, m, ixx, iyy, izz in zip(
            perfo['t'], perfo['xcg'], perfo['mass'], perfo['Ixx'], perfo['Iyy'], perfo['Izz']
        )
    ]

    # Create output structure
    motorData = {
        "thrust": thrustData,
        "t_xcg_mass_ixx_iyy_izz": tXcgMassInertiaData
    }

    # Save to file
    with open(filename, 'w') as f:
        json.dump(motorData, f, indent=2)

# Changing plot default settings
plt.rcParams["font.family"] = "Palatino Linotype"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 14
plt.rc('lines', linewidth = 1.5)

# Saving datetime
dateTime = datetime.datetime.now().strftime("%Y%m%d%H%M_")

# Save results
filePath = 'sim_' + dateTime + settings['grainShape']

# Setup the optimization vars
optVars['rpe'] = 20e-3
optVars['rpi'] = 7.5e-3
optVars['Lp']  = 150e-3
optVars['LpH'] = 169e-3
optVars['Pc0'] = 12

# Choose the geometry
settings['grainShape'] = 'cyl'# Set if results to save
saveResults = 1

# Run the simulation
chamber, nzl, perfo = engineSim(settings, optVars)

if saveResults:
    if settings['grainShape'] == 'cig':
    
        with open(filePath + '.txt', 'w') as file:
            file.write("SIMULATED ENGINE RESULTS:\n" + 
                       "ENGINE OUTPUTS:\n" +
                       "\t- Outer grain radius: " + str(optVars['rpe']*1e3) + "mm\n" +
                       "\t- Inner port radius: " + str(optVars['rpi']*1e3) + "mm\n" +
                       "\t- Total grain length: " + str(optVars['Lp']*1e3) + "mm\n" +
                       "\t- Initial chamber pressure: " + str(optVars['Pc0']) + "bar"
                       "NOZZLE OUTPUTS:\n" +
                       "\t- Inner convergent diameter: " + str(np.round(nzl['rc']*2e3, 1)) + "mm\n" + 
                       "\t- Inner throat diameter: " + str(np.round(nzl['rt']*2e3, 2)) + "mm\n" + 
                       "\t- Inner divergent diameter: " + str(np.round(nzl['re']*2e3, 1)) + "mm\n" +
                       "\t- Nozzle total length: " + str(np.round(nzl['Lnzl']*1e3, 1)) + "mm\n" +
                       "\t- Convergent angle (wrt centerline): " + str(np.round(settings['thConv']*180/np.pi)) + "°\n" + 
                       "\t- Divergent angle (wrt centerline): " + str(np.round(settings['thDiv']*180/np.pi)) + "°\n\n"
                       "PERFO OUTPUTS:\n" +
                       "\t- Total impulse: " + str(np.round(perfo['Itot'], 1)) + "Ns\n" + 
                       "\t- Max chamber pressure: " + str(np.round(np.max(perfo['Pc']), 1)) + "bar\n" + 
                       "\t- Initial thrust: " + str(np.round(perfo['T'][0])) + "N\n" +
                       "\t- Burning time: " + str(np.round(perfo['t'][-1], 1)) + "s\n")
    
    elif settings['grainShape'] == 'cyl':
    
        with open(filePath + '.txt', 'w') as file:
            file.write("SIMULATED ENGINE RESULTS:\n" + 
                       "ENGINE OUTPUTS:\n" +
                       "\t- Outer grain diameter: " + str(optVars['rpe']*2e3) + "mm\n" +
                       "\t- Inner port diameter: " + str(optVars['rpi']*2e3) + "mm\n" +
                       "\t- Total grain length: " + str(optVars['Lp']*1e3) + "mm\n" +
                       "\t- Initial chamber pressure: " + str(optVars['Pc0']) + "bar\n\n" + 
                       "NOZZLE OUTPUTS:\n" +
                       "\t- Inner convergent diameter: " + str(np.round(nzl['rc']*2e3, 1)) + "mm\n" + 
                       "\t- Inner throat diameter: " + str(np.round(nzl['rt']*2e3, 2)) + "mm\n" + 
                       "\t- Inner divergent diameter: " + str(np.round(nzl['re']*2e3, 1)) + "mm\n" +
                       "\t- Nozzle total length: " + str(np.round(nzl['Lnzl']*1e3, 1)) + "mm\n" +
                       "\t- Convergent angle (wrt centerline): " + str(np.round(settings['thConv']*180/np.pi)) + "°\n" + 
                       "\t- Divergent angle (wrt centerline): " + str(np.round(settings['thDiv']*180/np.pi)) + "°\n\n"
                       "PERFO OUTPUTS:\n" +
                       "\t- Total impulse: " + str(np.round(perfo['Itot'], 1)) + "Ns\n" + 
                       "\t- Max chamber pressure: " + str(np.round(np.max(perfo['Pc']), 1)) + "bar\n" + 
                       "\t- Initial thrust: " + str(np.round(perfo['T'][0])) + "N\n" +
                       "\t- Burning time: " + str(np.round(perfo['t'][-1], 1)) + "s\n")
    
    else:
    
        with open(filePath + '.txt', 'w') as file:
            file.write("SIMULATED ENGINE RESULTS:\n" + 
                       "ENGINE OUTPUTS:\n" +
                       "\t- Outer grain radius: " + str(optVars['rpe']*1e3) + "mm\n" +
                       "\t- Inner port radius: " + str(optVars['rpi']*1e3) + "mm\n" +
                       "\t- Total grain length: " + str(optVars['Lp']*1e3) + "mm\n" +
                       "\t- Inner hole depth: " + str(optVars['LpH']*1e3) + "mm\n" +
                       "\t- Initial chamber pressure: " + str(optVars['Pc0']) + "bar"
                       "NOZZLE OUTPUTS:\n" +
                       "\t- Inner convergent diameter: " + str(np.round(nzl['rc']*2e3, 1)) + "mm\n" + 
                       "\t- Inner throat diameter: " + str(np.round(nzl['rt']*2e3, 2)) + "mm\n" + 
                       "\t- Inner divergent diameter: " + str(np.round(nzl['re']*2e3, 1)) + "mm\n" +
                       "\t- Nozzle total length: " + str(np.round(nzl['Lnzl']*1e3, 1)) + "mm\n" +
                       "\t- Convergent angle (wrt centerline): " + str(np.round(settings['thConv']*180/np.pi)) + "°\n" + 
                       "\t- Divergent angle (wrt centerline): " + str(np.round(settings['thDiv']*180/np.pi)) + "°\n\n"
                       "PERFO OUTPUTS:\n" +
                       "\t- Total impulse: " + str(np.round(perfo['Itot'], 1)) + "Ns\n" + 
                       "\t- Max chamber pressure: " + str(np.round(np.max(perfo['Pc']), 1)) + "bar\n" + 
                       "\t- Initial thrust: " + str(np.round(perfo['T'][0])) + "N\n" +
                       "\t- Burning time: " + str(np.round(perfo['t'][-1], 1)) + "s\n")


# Save json file
writeMotorJson(perfo, filePath + '.json')

# Plot the results
plt.figure()
plt.plot(perfo['t'], perfo['Pc'])
plt.title('Chamber Pressure vs Time')
plt.xlabel('Time, $s$')
plt.ylabel('Pressure, $bar$')
gridMinor()

plt.figure()
plt.plot(perfo['t'], perfo['T'])
plt.title('Thrust vs Time')
plt.xlabel('Time, $s$')
plt.ylabel('Thrust, $N$')
gridMinor()

plt.figure()
plt.plot(perfo['t'], perfo['Pe'])
plt.title('Exhaust Pressure vs Time')
plt.xlabel('Time, $s$')
plt.ylabel('Pressure, $bar$')
gridMinor()