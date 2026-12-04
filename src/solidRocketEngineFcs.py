"""Internal ballistics, nozzle sizing and performance of a KNSB solid rocket motor."""
import os

import numpy as np
import scipy.io
from scipy.integrate import solve_ivp
from scipy.integrate import trapezoid as trapz
from scipy.interpolate import interp1d
from scipy.optimize import fsolve

# Locate CEA tables from this file, not from the working directory
ceaDir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cea")

# Keep CEA tables in memory after the first read
ceaTables = {}


def loadCeaTable(varName: str) -> np.ndarray:
    """Return the CEA table of varName ('R' [J/kg/K], 'Tc' [K], 'gamma' [-]) with shape (nOF, nPc)."""
    # Read the .mat file only the first time
    if varName not in ceaTables:
        mat = scipy.io.loadmat(os.path.join(ceaDir, varName + ".mat"))
        ceaTables[varName] = np.atleast_2d(mat[varName])
    return ceaTables[varName]


def interpMat(varName: str, settings: dict, Pc: float | np.ndarray) -> float | np.ndarray:
    """Interpolate a CEA property at chamber pressure Pc [bar] and settings['OF'] [-]."""
    # Extract table and grids
    table = loadCeaTable(varName)
    PcArray = settings["PcArray"]
    OFarray = settings["OFarray"]
    OF = settings["OF"]
    PcValues = np.asarray(Pc, dtype=float)

    # Stop outside the table, as the original interp1d did
    if np.any(PcValues < PcArray[0]) or np.any(PcValues > PcArray[-1]):
        raise ValueError(f"Pressure {PcValues} bar outside CEA table range [{PcArray[0]}, {PcArray[-1]}] bar")

    # Interpolate linearly in pressure for each OF row
    rows = np.array([np.interp(PcValues, PcArray, table[idxOF, :]) for idxOF in range(len(OFarray))])

    # Interpolate linearly in OF
    if len(OFarray) == 1:
        iVar = rows[0]
    else:
        if OF < OFarray[0] or OF > OFarray[-1]:
            raise ValueError(f"OF {OF} outside CEA table range [{OFarray[0]}, {OFarray[-1]}]")
        idxLow = min(np.searchsorted(OFarray, OF, side="right") - 1, len(OFarray) - 2)
        weight = (OF - OFarray[idxLow]) / (OFarray[idxLow + 1] - OFarray[idxLow])
        iVar = (1 - weight) * rows[idxLow] + weight * rows[idxLow + 1]

    # Return a float for scalar input
    if PcValues.ndim == 0:
        return float(iVar)
    return iVar


def characteristicVelocity(gam: float | np.ndarray, R: float | np.ndarray, Tc: float | np.ndarray) -> float | np.ndarray:
    """Return ideal c* [m/s] from gamma [-], R [J/kg/K] and Tc [K]."""
    # Evaluate ideal characteristic velocity
    return np.sqrt(gam * R * Tc) / (gam * np.sqrt((2 / (gam + 1)) ** ((gam + 1) / (gam - 1))))


def burningRateKNSB(Pc: float) -> tuple[float, float, float]:
    """Return KNSB burning rate [m/s] and Vieille coefficients a [mm/s/MPa^n], n [-] at Pc [bar]."""
    # Convert pressure from bar to MPa
    Pc = Pc * 1e-1

    # Define Vieille coefficients by pressure range (Nakka, https://www.nakka-rocketry.net/bntest.html)
    aSpan = np.array([10.71, 8.763, 7.852, 3.907, 9.653])
    nSpan = np.array([0.625, -0.314, -0.013, 0.535, 0.064])
    PcSpan = np.array([0.103, 0.807, 1.50, 3.79, 7.03])

    # Select coefficients of the pressure range
    if Pc > PcSpan[-1]:
        aInterp = aSpan[-1]
        nInterp = nSpan[-1]
    else:
        aInterp = interp1d(PcSpan, aSpan, kind="previous")(Pc)
        nInterp = interp1d(PcSpan, nSpan, kind="previous")(Pc)

    # Evaluate burning rate in m/s
    dy = aInterp * Pc**nInterp * 1e-3

    return dy, aInterp, nInterp


def pressureBurningEvolCig(t: float, varArray: np.ndarray, settings: dict, optVars: dict) -> np.ndarray:
    """Return d/dt of [Pc [bar], burnt length y [m], throat radius rt [m]] for a cigarette grain."""
    # Extract settings
    etacS = settings["etacS"]
    rhop = settings["rhop"]
    eRate = settings["erosionRate"]

    # Extract design variables
    rpe = optVars["rpe"]

    # Extract state
    Pc = varArray[0] * 1e5
    y = varArray[1]
    rt = varArray[2]

    # Convert pressure to bar for interpolation
    Pci = Pc * 1e-5

    # Interpolate CEA properties
    R = interpMat("R", settings, Pci)
    Tc = interpMat("Tc", settings, Pci)
    gam = interpMat("gamma", settings, Pci)

    # Evaluate characteristic velocity
    cS = characteristicVelocity(gam, R, Tc)

    # Evaluate throat area
    At = np.pi * rt**2

    # Evaluate state derivatives
    dy, _, _ = burningRateKNSB(Pci)
    dPc = R * Tc / (np.pi * (rpe**2) * y) * (rhop * np.pi * (rpe**2) * dy - Pc * At / (etacS * cS) - Pc * np.pi * (rpe**2) * dy / (R * Tc)) * 1e-5
    drt = eRate

    return np.array([dPc, dy, drt])


def pressureBurningEvolCyl(t: float, varArray: np.ndarray, settings: dict, optVars: dict) -> np.ndarray:
    """Return d/dt of [Pc [bar], port radius rpi [m], throat radius rt [m]] for a cylindrical port grain."""
    # Extract settings
    etacS = settings["etacS"]
    rhop = settings["rhop"]
    y0 = settings["y0"]
    eRate = settings["erosionRate"]

    # Extract design variables
    rpe = optVars["rpe"]
    Lp = optVars["Lp"]

    # Extract state
    Pc = varArray[0] * 1e5
    rpi = varArray[1]
    rt = varArray[2]

    # Convert pressure to bar for interpolation
    Pci = Pc * 1e-5

    # Interpolate CEA properties
    R = interpMat("R", settings, Pci)
    Tc = interpMat("Tc", settings, Pci)
    gam = interpMat("gamma", settings, Pci)

    # Evaluate characteristic velocity
    cS = characteristicVelocity(gam, R, Tc)

    # Evaluate throat area
    At = np.pi * rt**2

    # Evaluate state derivatives
    dr, _, _ = burningRateKNSB(Pci)
    dPc = R * Tc / (np.pi * Lp * rpi**2 + np.pi * y0 * rpe**2) * (rhop * 2 * np.pi * Lp * rpi * dr - Pc * At / (etacS * cS) - Pc * 2 * np.pi * Lp * rpi * dr / (R * Tc)) * 1e-5
    drt = eRate

    return np.array([dPc, dr, drt])


def pressureBurningEvolEndBurn(t: float, varArray: np.ndarray, settings: dict, optVars: dict) -> np.ndarray:
    """Return d/dt of [Pc [bar], rpi [m], hole depth LpH [m], rt [m]] for a cigarette plus port grain."""
    # Extract settings
    etacS = settings["etacS"]
    rhop = settings["rhop"]
    eRate = settings["erosionRate"]

    # Extract state
    Pc = varArray[0] * 1e5
    rpi = varArray[1]
    LpH = varArray[2]
    rt = varArray[3]

    # Convert pressure to bar for interpolation
    Pci = Pc * 1e-5

    # Interpolate CEA properties
    R = interpMat("R", settings, Pci)
    Tc = interpMat("Tc", settings, Pci)
    gam = interpMat("gamma", settings, Pci)

    # Evaluate characteristic velocity
    cS = characteristicVelocity(gam, R, Tc)

    # Evaluate throat area
    At = np.pi * rt**2

    # Evaluate state derivatives
    dr, _, _ = burningRateKNSB(Pci)
    dPc = R * Tc * ((rhop - Pc / (R * Tc)) * dr * (2 * LpH + rpi) / (rpi * LpH) - Pc * At / (etacS * cS * (np.pi * rpi**2 * LpH))) * 1e-5
    drt = eRate

    return np.array([dPc, dr, dr, drt])


def nozzleDesign(settings: dict, optVars: dict, nzl: dict, chamber: dict, At: float) -> dict:
    """Size the conical nozzle from throat area At [m^2]; lengths in m, masses in kg."""
    # Extract settings
    Pe = settings["Pe"]
    thConv = settings["thConv"]
    thDiv = settings["thDiv"]
    rhoNzl = settings["rhoNzl"]
    conv2grainThickness = settings["conv2grainThickness"]

    # Extract chamber geometry
    rInCh = chamber["rInCh"]

    # Extract design variables
    Pc0 = optVars["Pc0"] * 1e5
    rpe = optVars["rpe"]

    # Convert pressure to bar for interpolation
    Pc0i = Pc0 * 1e-5

    # Interpolate CEA properties
    gam = interpMat("gamma", settings, Pc0i)

    # Evaluate exit Mach number from isentropic expansion
    Me = np.sqrt(((Pc0 / Pe) ** ((gam - 1) / gam) - 1) * 2 / (gam - 1))

    # Evaluate area ratio
    nzlEps = 1 / Me * np.sqrt(((1 + (gam - 1) / 2 * Me**2) / (1 + (gam - 1) / 2)) ** ((gam + 1) / (gam - 1)))

    # Evaluate exit area
    Ae = nzlEps * At

    # Evaluate radii
    re = np.sqrt(Ae / np.pi)
    rt = np.sqrt(At / np.pi)
    rc = rpe - conv2grainThickness

    # Evaluate convergent and divergent lengths
    Lc = (rc - rt) / np.tan(thConv)
    Ld = (re - rt) / np.tan(thDiv)

    # Evaluate divergence loss factor
    nzlLoss = 0.5 * (1 + np.cos(thDiv))

    # Evaluate nozzle volume
    Vnzl = np.pi * rInCh**2 * (Lc + Ld) - np.pi * Lc * (rt**2 + rt * rc + rc**2) / 3 - np.pi * Ld * (rt**2 + rt * re + re**2) / 3

    # Evaluate nozzle mass
    mNzl = Vnzl * rhoNzl

    # Store nozzle outputs
    nzl["Ae"] = Ae
    nzl["re"] = re
    nzl["nzlEps"] = nzlEps
    nzl["At"] = At
    nzl["rt"] = rt
    nzl["rc"] = rc
    nzl["mNzl"] = mNzl
    nzl["Lnzl"] = Lc + Ld
    nzl["nzlLoss"] = nzlLoss

    return nzl


def engineDesign(settings: dict, optVars: dict) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Integrate internal ballistics and size chamber and nozzle; returns chamber, nzl, t [s], state."""
    # Initialize output dictionaries
    nzl = {}
    chamber = {}

    # Extract settings
    rhop = settings["rhop"]
    etacS = settings["etacS"]
    tMax = settings["tMax"]
    y0 = settings["y0"]
    thCh = settings["thChamber"]
    thLiner = settings["thLiner"]
    LaddCh = settings["LaddCh"]
    rhoCh = settings["rhoCh"]
    rhoLin = settings["rhoLin"]
    nzlCoveredFraction = settings["nzlCoveredFraction"]

    # Extract design variables
    rpe = optVars["rpe"]
    Pc0 = optVars["Pc0"] * 1e5
    Lp = optVars["Lp"]

    # Convert pressure to bar for interpolation
    Pc0i = Pc0 * 1e-5

    # Interpolate CEA properties
    R = interpMat("R", settings, Pc0i)
    Tc = interpMat("Tc", settings, Pc0i)
    gam = interpMat("gamma", settings, Pc0i)

    # Evaluate characteristic velocity
    cS = characteristicVelocity(gam, R, Tc)

    # Define solver options shared by all integrations
    solverOptions = {"method": settings["ivpSolver"], "rtol": settings["relTol"], "atol": settings["absTol"],
                     "max_step": 0.1, "dense_output": True}

    if settings["grainShape"] == "cig":
        # Evaluate initial burning rate
        dy0, _, _ = burningRateKNSB(Pc0i)

        # Evaluate burning area
        Ab = np.pi * rpe**2

        # Evaluate initial throat area and radius
        At0 = etacS * cS / Pc0 * (rhop - Pc0 / (R * Tc)) * Ab * dy0
        rt0 = np.sqrt(At0 / np.pi)

        # Define initial state
        sol0 = np.array([Pc0i, y0, rt0])

        def burnOut(t: float, y: np.ndarray, settings: dict, optVars: dict) -> float:
            """Return remaining grain length [m]; zero at burnout."""
            # Evaluate remaining length
            return optVars["Lp"] - (y[1] - settings["y0"])
        burnOut.terminal = True
        burnOut.direction = 0

        # Integrate pressure and burnt length
        sol = solve_ivp(pressureBurningEvolCig, np.array([0, tMax]), sol0, args=(settings, optVars), events=burnOut, **solverOptions)

    elif settings["grainShape"] == "cyl":
        # Extract initial port radius
        rpi0 = optVars["rpi"]

        # Evaluate initial burning rate
        dr0, _, _ = burningRateKNSB(Pc0i)

        # Evaluate burning area
        Ab = 2 * np.pi * Lp * rpi0

        # Evaluate initial throat area and radius
        At0 = etacS * cS / Pc0 * (rhop - Pc0 / (R * Tc)) * Ab * dr0
        rt0 = np.sqrt(At0 / np.pi)

        # Define initial state
        sol0 = np.array([Pc0i, rpi0, rt0])

        def burnOut(t: float, y: np.ndarray, settings: dict, optVars: dict) -> float:
            """Return remaining web [m]; zero at burnout."""
            # Evaluate remaining web
            return optVars["rpe"] - y[1]
        burnOut.terminal = True
        burnOut.direction = 0

        # Integrate pressure and port radius
        sol = solve_ivp(pressureBurningEvolCyl, np.array([0, tMax]), sol0, args=(settings, optVars), events=burnOut, **solverOptions)

    else:
        # Extract initial port radius and hole depth
        rpi0 = optVars["rpi"]
        LpH0 = optVars["LpH"]

        # Evaluate initial burning rate
        dr0, _, _ = burningRateKNSB(Pc0i)

        # Evaluate burning area
        Ab = 2 * np.pi * rpi0 * LpH0 + np.pi * rpi0**2

        # Evaluate initial throat area and radius
        At0 = etacS * cS / Pc0 * (rhop - Pc0 / (R * Tc)) * Ab * dr0
        rt0 = np.sqrt(At0 / np.pi)

        # Define initial state
        sol0 = np.array([Pc0i, rpi0, LpH0, rt0])

        def burnOutLong(t: float, y: np.ndarray, settings: dict, optVars: dict) -> float:
            """Return remaining length [m]; zero when the hole reaches the grain end."""
            # Pick the length state of the 3- or 4-state system
            if len(y) == 3:
                return optVars["Lp"] - y[2]
            return optVars["Lp"] - y[1]
        burnOutLong.terminal = True
        burnOutLong.direction = 0

        def burnOutLat(t: float, y: np.ndarray, settings: dict, optVars: dict) -> float:
            """Return remaining web [m]; zero when the port reaches the outer radius."""
            # Evaluate remaining web
            return optVars["rpe"] - y[1]
        burnOutLat.terminal = True
        burnOutLat.direction = 0

        # Integrate until the first burnout event
        sol = solve_ivp(pressureBurningEvolEndBurn, np.array([0, tMax]), sol0, args=(settings, optVars), events=(burnOutLong, burnOutLat), **solverOptions)

        if np.size(sol["t_events"][1]) > 0:
            # Continue as a cigarette after lateral burnout
            tEvent = sol["t"][-1]
            sol0Cig = np.array([sol["y"][0, -1], sol["y"][2, -1], sol["y"][3, -1]])
            solCig = solve_ivp(pressureBurningEvolCig, np.array([tEvent, tMax]), sol0Cig, args=(settings, optVars), events=burnOutLong, **solverOptions)

            # Insert the frozen port radius as second state
            oldRow = solCig["y"][1, :].copy()
            solCig["y"][1, :] = np.ones((1, len(solCig["t"]))) * sol["y"][1, -1]
            solCig["y"] = np.vstack([solCig["y"], oldRow])

        elif np.size(sol["t_events"][0]) > 0:
            # Continue as a cylindrical port after longitudinal burnout
            tEvent = sol["t"][-1]
            sol0Cyl = np.array([sol["y"][0, -1], sol["y"][1, -1], sol["y"][3, -1]])
            solCyl = solve_ivp(pressureBurningEvolCyl, np.array([tEvent, tMax]), sol0Cyl, args=(settings, optVars), events=burnOutLat, **solverOptions)

            # Append the frozen hole depth as last state
            solCyl["y"] = np.vstack([solCyl["y"], np.ones((1, len(solCyl["t"]))) * sol["y"][2, -1]])

        # Join the two integration phases
        if np.size(sol["t_events"][1]) > 0:
            sol["t"] = np.append(sol["t"], solCig["t"])
            sol["y"] = np.append(sol["y"], solCig["y"], axis=1)
        elif np.size(sol["t_events"][0]) > 0:
            sol["t"] = np.append(sol["t"], solCyl["t"])
            sol["y"] = np.append(sol["y"], solCyl["y"], axis=1)

    # Stop on integration failure
    if sol.status == -1:
        print("[ERROR] Integration exit with an error.\n")
        return

    # Extract solution
    t = sol["t"]
    sol = sol["y"]

    # Evaluate propellant mass history
    if settings["grainShape"] == "cig":
        mP = np.pi * rpe**2 * sol[1, :] * rhop
    elif settings["grainShape"] == "cyl":
        mP = np.pi * (rpe**2 - sol[1, :] ** 2) * Lp * rhop
    else:
        mP = np.pi * (rpe**2 * Lp - sol[1, :] ** 2 * sol[2, :]) * rhop

    # Evaluate chamber radii
    rInCh = rpe + 2 * thLiner
    rOutCh = rInCh + 2 * thCh
    chamber["rInCh"] = rInCh
    chamber["rOutCh"] = rOutCh

    # Size the nozzle
    nzl = nozzleDesign(settings, optVars, nzl, chamber, At0)

    # Evaluate chamber length and masses
    Lch = LaddCh + nzlCoveredFraction * nzl["Lnzl"] + Lp
    mCh = np.pi * (rOutCh**2 - rInCh**2) * Lch * rhoCh
    mLin = np.pi * (rInCh**2 - rpe**2) * Lp * rhoLin

    # Store chamber outputs
    chamber["Lch"] = Lch
    chamber["mCh"] = mCh
    chamber["mLin"] = mLin
    chamber["mProp"] = mP
    chamber["rpe"] = rpe
    chamber["Lp"] = Lp

    return chamber, nzl, t, sol


def enginePerformance(settings: dict, chamber: dict, nzl: dict, t: np.ndarray, sol: np.ndarray) -> dict:
    """Return thrust [N], Isp [s], Itot [N s], Pc [bar], mass [kg], xcg [m] and inertias [kg m^2] over t [s]."""
    # Extract settings
    etacS = settings["etacS"]
    pe = settings["Pe"]
    patm = settings["Patm"]
    g0 = settings["g0"]
    grainShape = settings["grainShape"]

    # Extract nozzle outputs
    at = nzl["At"]
    nzlLoss = nzl["nzlLoss"]
    nzlEps = nzl["nzlEps"]
    lnzl = nzl["Lnzl"]
    mNzl = nzl["mNzl"]

    # Extract chamber outputs
    lch = chamber["Lch"]
    mCh = chamber["mCh"]
    mLin = chamber["mLin"]
    rInCh = chamber["rInCh"]
    rOutCh = chamber["rOutCh"]
    mProp = chamber["mProp"]
    rpe = chamber["rpe"]
    lp = chamber["Lp"]

    # Extract pressure history in Pa
    pc = sol[0, :] * 1e5
    nt = len(t)

    # Evaluate propellant position and axial inertia by grain shape
    if grainShape == "cig":
        y = sol[1, :]
        xProp = y / 2
        IxxProp = 0.5 * mProp * rpe**2
        IyyProp = (1 / 12) * mProp * (3 * rpe**2 + y**2)
    elif grainShape == "cyl":
        rpi = sol[1, :]
        xProp = np.full(nt, lp / 2)
        rMean = (rpi + rpe) / 2
        IxxProp = 0.5 * mProp * rMean**2
        IyyProp = 0.5 * mProp * rMean**2
    else:
        rpi = sol[1, :]
        LbH = sol[2, :]
        xProp = LbH / 2
        rMean = (rpi + rpe) / 2
        IxxProp = 0.5 * mProp * rMean**2
        IyyProp = (1 / 12) * mProp * (3 * rpe**2 + LbH**2)

    # Interpolate CEA properties along the pressure history
    pci = pc * 1e-5
    R = interpMat("R", settings, pci)
    Tc = interpMat("Tc", settings, pci)
    gam = interpMat("gamma", settings, pci)

    # Evaluate characteristic velocity
    cStar = characteristicVelocity(gam, R, Tc)

    # Evaluate thrust coefficient
    cThrust = np.sqrt(2 * gam**2 / (gam - 1) * (2 / (gam + 1)) ** ((gam + 1) / (gam - 1)) * (1 - (pe / pc) ** ((gam - 1) / gam))) + (pe - patm) / pc * nzlEps

    # Evaluate thrust, mass flow rate, specific and total impulse
    thrust = cThrust * pc * at * nzlLoss
    mfrp = pc * at / (etacS * cStar)
    isp = thrust / (mfrp * g0)
    itot = trapz(thrust, t)

    def areaRatioResidual(me: np.ndarray) -> np.ndarray:
        """Return area ratio residual [-] for exit Mach number me [-]."""
        # Evaluate area ratio error
        return nzlEps - 1 / me * np.sqrt(((1 + (gam - 1) / 2 * me**2) / (1 + (gam - 1) / 2)) ** ((gam + 1) / (gam - 1)))

    # Solve exit Mach number and exit pressure in bar
    me = fsolve(areaRatioResidual, 2 * np.ones_like(gam))
    peArr = pc * (1 + (gam - 1) / 2 * me**2) ** (-gam / (gam - 1)) * 1e-5

    # Define component CG positions
    xNzl = -lnzl / 2
    xCh = (lch - lnzl) / 2
    xLin = xCh

    # Evaluate fixed component inertias
    IxxNzl = 0.5 * mNzl * rInCh**2
    IyyNzl = (1 / 12) * mNzl * (3 * rInCh**2 + lnzl**2)
    IxxCh = 0.5 * mCh * rInCh**2
    IyyCh = (1 / 12) * mCh * (3 * (rInCh**2 + rOutCh**2) + lch**2)
    IxxLin = 0.5 * mLin * rpe**2
    IyyLin = (1 / 12) * mLin * (3 * rpe**2 + lp**2)

    # Evaluate total mass and CG history
    mTot = mNzl + mCh + mLin + mProp
    xcg = (mNzl * xNzl + mCh * xCh + mLin * xLin + mProp * xProp) / mTot

    # Evaluate component distances from CG
    dNzl = xNzl - xcg
    dCh = xCh - xcg
    dLin = xLin - xcg
    dProp = xProp - xcg

    # Apply parallel axis theorem
    IxxTot = IxxNzl + mNzl * dNzl**2 + IxxCh + mCh * dCh**2 + IxxLin + mLin * dLin**2 + IxxProp + mProp * dProp**2
    IyyTot = IyyNzl + mNzl * dNzl**2 + IyyCh + mCh * dCh**2 + IyyLin + mLin * dLin**2 + IyyProp + mProp * dProp**2

    # Assume axisymmetry
    IzzTot = IyyTot.copy()

    # Collect outputs
    perfo = {
        "t": t,
        "T": thrust,
        "mfrp": mfrp,
        "Isp": isp,
        "Itot": itot,
        "Pc": pc * 1e-5,
        "Me": me,
        "Pe": peArr,
        "tb": t,
        "xcg": xcg,
        "Ixx": IxxTot,
        "Iyy": IyyTot,
        "Izz": IzzTot,
        "mProp": mProp,
        "mass": mCh + mLin + mNzl + mProp,
    }

    return perfo


def engineSim(settings: dict, optVars: dict) -> tuple[dict, dict, dict]:
    """Design the motor and evaluate its performance; returns chamber, nzl and perfo dictionaries."""
    # Design the engine
    chamber, nzl, t, sol = engineDesign(settings, optVars)

    # Evaluate engine performance
    perfo = enginePerformance(settings, chamber, nzl, t, sol)

    return chamber, nzl, perfo
