"""Motor, propellant, nozzle and solver settings shared by simulator and optimizer (data only)."""
import numpy as np

settings = {}

# Define propellant
settings["Prop"] = "KNSB"
settings["rhop"] = 1820                                 # Propellant density [kg/m^3]
settings["OF"] = 1.85                                   # Oxidizer to fuel ratio [-]
settings["etacS"] = 0.9                                 # Characteristic velocity efficiency [-]
settings["tMax"] = 10                                   # Maximum integration time [s]

# Define CEA table grids (must match the tables in cea/)
settings["PcArray"] = np.linspace(5, 100, 191)          # Chamber pressure grid [bar]
settings["OFarray"] = np.array([settings["OF"]])        # Oxidizer to fuel ratio grid [-]

# Define nozzle
settings["thConv"] = 40 * np.pi / 180                   # Convergent half angle [rad]
settings["thDiv"] = 15 * np.pi / 180                    # Divergent half angle [rad]
settings["rhoNzl"] = 1400                               # Nozzle density [kg/m^3]
settings["nzlMinThickness"] = 1.5e-3                    # Minimum nozzle thickness [m]

# Define engine
settings["grainShape"] = "cyl"                          # Grain shape: 'cig', 'cyl' or 'endBurn'
settings["conv2grainThickness"] = 2e-3                  # Convergent inlet to grain radial gap [m]
settings["nzlCoveredFraction"] = 0.4                    # Nozzle length fraction inside chamber [-]
settings["erosionRate"] = 0.5e-3                        # Throat radius erosion rate [m/s]
settings["thChamber"] = 2e-3                            # Chamber wall thickness [m]
settings["thLiner"] = 3e-3                              # Liner thickness [m]
settings["LaddCh"] = 50e-3                              # Additional chamber length [m]
settings["rhoCh"] = 1800                                # Chamber density [kg/m^3]
settings["rhoLin"] = 1400                               # Liner density [kg/m^3]
settings["Pe"] = 1e5                                    # Design exit pressure [Pa]
settings["y0"] = 5e-3                                   # Initial free volume length [m]

# Define environment
settings["Patm"] = 1e5                                  # Ambient pressure [Pa]
settings["g0"] = 9.806                                  # Standard gravity [m/s^2]

# Define ODE solver
settings["ivpSolver"] = "BDF"
settings["relTol"] = 1e-3
settings["absTol"] = 1e-6
