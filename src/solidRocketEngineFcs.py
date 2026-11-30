import numpy as np
import scipy.io
from scipy.interpolate import interp1d
from scipy.integrate import trapezoid as trapz
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve


def burningRateKNSB(Pc):
    '''
    Interpolates the ballistic coefficient of solid propellant KNSB for the application with Vieille's law
    '''
    # Convert Pc from Pa to MPa
    Pc = Pc*1e-1

    # Definition of burning rate coeffs according to Nakka: https://www.nakka-rocketry.net/bntest.html
    aSpan  = np.array([10.71 , 8.763 , 7.852 , 3.907 , 9.653])
    nSpan  = np.array([0.625 , -0.314 , -0.013 , 0.535 , 0.064])
    PcSpan = np.array([0.103 , 0.807 , 1.50 , 3.79 , 7.03])

    # Interpolated values of a and n according to input pressure
    if Pc > PcSpan[-1]:
        aInterp = aSpan[-1]
        nInterp = nSpan[-1]
    else:
        aInterp = interp1d(PcSpan, aSpan, kind='previous')(Pc)
        nInterp = interp1d(PcSpan, nSpan, kind='previous')(Pc)

    # Compute burning rate, m
    dy = aInterp*Pc**nInterp * 1e-3

    return dy, aInterp, nInterp


def pressureBurningEvolCig(t, varArray, settings, optVars):
    '''
    System of differential equations to solve the pressure and grain length evolution with time. The function is valid for cigarette solid rocket grains only.
    '''
    # Extract settings
    etacS = settings['etacS']
    rhop  = settings['rhop']
    eRate = settings['erosionRate']
    
    # Extract opt. parameters
    rpe = optVars['rpe']

    # Extract variables
    Pc = varArray[0]*1e5
    y  = varArray[1]
    rt = varArray[2]

    # Compute pressure for interpolation
    Pci = Pc*1e-5

    # Interpolate coefficients
    R   = interpMat('R', settings, Pci)
    Tc  = interpMat('Tc', settings, Pci)
    gam = interpMat('gamma', settings, Pci)

    # Compute cstar
    cS = np.sqrt(gam*R*Tc)/(gam*np.sqrt((2/(gam+1))**((gam+1)/(gam-1))))
    
    # Compute nozzle throat area
    At = np.pi*rt**2
    
    # Write system of diff. eqs.
    dy, _, _  = burningRateKNSB(Pci)
    dPc = R*Tc/(np.pi*(rpe**2)*y) * (rhop*np.pi*(rpe**2)*dy - Pc*At/(etacS*cS) - Pc*np.pi*(rpe**2)*dy/(R*Tc))*1e-5
    drt = eRate
    # Save solution
    solArray = np.array([dPc , dy , drt])

    return solArray


def pressureBurningEvolCyl(t, varArray, settings, optVars):
    '''
    System of differential equations to solve the pressure and grain length evolution with time. The function is valid for cigarette solid rocket grains only.
    '''
    # Extract settings
    etacS = settings['etacS']
    rhop  = settings['rhop']
    y0    = settings['y0']
    
    # Extract opt. parameters
    rpe = optVars['rpe']
    Lp  = optVars['Lp']
    eRate = settings['erosionRate']

    # Extract variables
    Pc  = varArray[0]*1e5
    rpi = varArray[1]
    rt  = varArray[2]

    # Compute pressure for interpolation
    Pci = Pc*1e-5

    # Interpolate coefficients
    R   = interpMat('R', settings, Pci)
    Tc  = interpMat('Tc', settings, Pci)
    gam = interpMat('gamma', settings, Pci)

    # Compute cstar
    cS = np.sqrt(gam*R*Tc)/(gam*np.sqrt((2/(gam+1))**((gam+1)/(gam-1))))
    
    # Compute nozzle throat area
    At = np.pi*rt**2
    
    # Write system of diff. eqs.
    dr, _, _  = burningRateKNSB(Pci)
    dPc = R*Tc/(np.pi*Lp*rpi**2 + np.pi*y0*rpe**2) * (rhop*2*np.pi*Lp*rpi*dr - Pc*At/(etacS*cS) - Pc*2*np.pi*Lp*rpi*dr/(R*Tc))*1e-5
    drt = eRate
    
    # Save solution
    solArray = np.array([dPc , dr, drt])

    return solArray


def pressureBurningEvolEndBurn(t, varArray, settings, optVars):
    '''
    System of differential equations to solve the pressure and grain length evolution with time. The function is valid for cigarette solid rocket grains only.
    '''
    # Extract settings
    etacS = settings['etacS']
    rhop  = settings['rhop']
    eRate = settings['erosionRate']

    # Extract variables
    Pc  = varArray[0]*1e5
    rpi = varArray[1]
    LpH = varArray[2]
    rt  = varArray[3]

    # Compute pressure for interpolation
    Pci = Pc*1e-5

    # Interpolate coefficients
    R   = interpMat('R', settings, Pci)
    Tc  = interpMat('Tc', settings, Pci)
    gam = interpMat('gamma', settings, Pci)

    # Compute cstar
    cS = np.sqrt(gam*R*Tc)/(gam*np.sqrt((2/(gam+1))**((gam+1)/(gam-1))))
        
    # Compute nozzle throat area
    At = np.pi*rt**2
    
    # Write system of diff. eqs.
    dr, _, _ = burningRateKNSB(Pci)
    dPc = R*Tc*( (rhop - Pc/(R*Tc))*dr*(2*LpH + rpi)/(rpi*LpH) - Pc*At/(etacS*cS*(np.pi*rpi**2*LpH)) )*1e-5
    drt = eRate
    # Save solution
    solArray = np.array([dPc , dr , dr, drt])

    return solArray


def interpMat(varName, settings, Pc):
    '''
    The function imports .mat file from <path> and interpolates in OF and pressure to obtain <iVar>.
    '''
    # Define path
    path = './CEA/' + varName + '.mat'
    
    # Import .mat file
    mat = scipy.io.loadmat(path)
    targetVar = mat[varName]

    # Extract arrays from settings
    OFarray = settings['OFarray']
    PcArray = settings['PcArray']
    OF      = settings['OF']

    # Initialize yVec
    yVec = []

    # Perform linear interpolation over pressure
    for idxOF in range(len(OFarray)):
        # Interpolate value of iVar for each OF, @Pc
        y = interp1d(PcArray, targetVar[idxOF,:])(Pc)

        # Build array of interpolated pressure values, at variable OF
        yVec.append(y)

    iVar = float(interp1d(OFarray, yVec)(OF))

    return iVar


def nozzleDesign(settings, optVars, nzl, chamber, At):
    '''
    Designs the solid rockt nozzle. Outputs: geometry of the nozzle.
    '''
    # Extract inputs from settings
    Pe      = settings['Pe']
    thConv  = settings['thConv']
    thDiv   = settings['thDiv']
    rhoNzl  = settings['rhoNzl']
    conv2grainThickness = settings['conv2grainThickness']

    # Extract inputs from chamber
    rInCh = chamber['rInCh']

    # Extract optimization vars
    Pc0 = optVars['Pc0']*1e5
    rpe = optVars['rpe']

    # Compute pressure for interpolation/integration
    Pc0i = Pc0*1e-5

    # Interpolate coefficients
    gam = interpMat('gamma', settings, Pc0i)

    # Solve isentropic for Mach number @exhaust
    Me = np.sqrt(((Pc0/Pe)**((gam-1)/gam) - 1)*2/(gam-1))

    # Solve area-ratio equation
    nzlEps = 1/Me * np.sqrt(((1 + (gam-1)/2 * Me**2)/(1 + (gam-1)/2))**((gam+1)/(gam-1)))

    # Compute exhaust area
    Ae = nzlEps*At
    
    # Compute radii
    re = np.sqrt(Ae/np.pi)
    rt = np.sqrt(At/np.pi)
    rc = rpe - conv2grainThickness

    # Compute convergent length
    Lc = (rc - rt)/np.tan(thConv)
    Ld = (re - rt)/np.tan(thDiv)

    # 2D loss coefficient
    nzlLoss = 0.5*(1 + np.cos(thDiv))

    # Compute nozzle volume
    Vnzl = np.pi*rInCh**2*(Lc+Ld) - np.pi*Lc*(rt**2 + rt*rc + rc**2)/3 - np.pi*Ld*(rt**2 + rt*re + re**2)/3

    # Compute nozzle mass
    mNzl = Vnzl * rhoNzl

    # Save parameters in nozzle dictionary
    nzl['Ae']      = Ae
    nzl['re']      = re
    nzl['nzlEps']  = nzlEps
    nzl['At']      = At
    nzl['rt']      = rt
    nzl['rc']      = rc
    nzl['mNzl']    = mNzl
    nzl['Lnzl']    = Lc + Ld
    nzl['nzlLoss'] = nzlLoss

    return nzl
    

def engineDesign(settings, optVars):
    '''
    Designs the solid rockt engine. Outputs: performances and size of the rocket motor.
    '''
    # Initialize output dictionaries
    nzl = {}
    chamber = {}
    
    # Extract inputs from settings
    rhop    = settings['rhop']
    etacS   = settings['etacS']
    tMax    = settings['tMax']
    y0      = settings['y0']
    thCh    = settings['thChamber']
    thLiner = settings['thLiner']
    LaddCh  = settings['LaddCh']
    rhoCh   = settings['rhoCh']
    rhoLin  = settings['rhoLin']
    nzlCoveredFraction = settings['nzlCoveredFraction']

    # Extract optimization vars
    rpe = optVars['rpe']
    Pc0 = optVars['Pc0']*1e5
    Lp  = optVars['Lp']

    # Compute pressure for interpolation/integration
    Pc0i = Pc0*1e-5
    
    # Interpolate coefficients
    R   = interpMat('R', settings, Pc0i)
    Tc  = interpMat('Tc', settings, Pc0i)
    gam = interpMat('gamma', settings, Pc0i)

    # Compute cstar
    cS = np.sqrt(gam*R*Tc)/(gam*np.sqrt((2/(gam+1))**((gam+1)/(gam-1))))

    if settings['grainShape'] == 'cig':
        # Compute initial burning rate
        dy0, _, _ = burningRateKNSB(Pc0i)

        # Define burning area
        Ab = np.pi*rpe**2
        
        # Compute initial throat area
        At0 = etacS*cS/Pc0 * (rhop - Pc0/(R*Tc)) * Ab*dy0
        
        # Compute initial throat radius
        rt0 = np.sqrt(At0/np.pi)
        
        # Compute propellant mass
        mP0 = np.pi*rpe**2*Lp * rhop

        # Define initial conditions
        sol0 = np.array([Pc0i , y0 , rt0])

        def burnOut(t, y, settings, optVars):
            # Extract grain lengths
            Lp = optVars['Lp']
            yb = y[1] - settings['y0']

            # Compute event
            event = Lp - yb
            return event
        burnOut.terminal = True
        burnOut.direction = 0

        # Determine pressure evolution and grain length burnt
        sol = solve_ivp(pressureBurningEvolCig, np.array([0 , tMax]), sol0, args=(settings, optVars), method=settings['ivpSolver'], events=burnOut, rtol=settings['relTol'], atol=settings['absTol'], max_step=0.1, dense_output=True)
            
    elif settings['grainShape'] == 'cyl':
        # Extract inner radius optimization var
        rpi0 = optVars['rpi']
        
        # Compute initial burning rate
        dr0, _, _ = burningRateKNSB(Pc0i)

        # Define burning area
        Ab = 2*np.pi*Lp*rpi0
        
        # Compute throat area
        At0 = etacS*cS/Pc0 * (rhop - Pc0/(R*Tc)) * Ab*dr0
        
        # Compute initial throat radius
        rt0 = np.sqrt(At0/np.pi)
        
        # Compute propellant mass
        mP0 = np.pi*(rpe**2 - rpi0**2)*Lp * rhop

        # Define initial conditions
        sol0 = np.array([Pc0i , rpi0 , rt0])

        def burnOut(t, y, settings, optVars):
            # Extract grain shape
            rpe = optVars['rpe']

            # Compute event
            event = rpe - y[1]
            return event
        burnOut.terminal = True
        burnOut.direction = 0
        
        # Determine pressure evolution and grain length burnt
        sol = solve_ivp(pressureBurningEvolCyl, np.array([0 , tMax]), sol0, args=(settings, optVars), method=settings['ivpSolver'], events=burnOut, rtol=settings['relTol'], atol=settings['absTol'], max_step=0.1, dense_output=True)
    else:
        # Extract inner radius optimization var
        rpi0 = optVars['rpi']
        LpH0  = optVars['LpH']
        
        # Compute initial burning rate
        dr0, _, _ = burningRateKNSB(Pc0i)

        # Define burning area
        Ab = 2*np.pi*rpi0*LpH0 + np.pi*rpi0**2
        
        # Compute throat area
        At0 = etacS*cS/Pc0 * (rhop - Pc0/(R*Tc)) * Ab*dr0
        
        # Compute initial throat radius
        rt0 = np.sqrt(At0/np.pi)
        
        # Compute propellant mass
        mP0 = np.pi*(rpe**2*Lp - rpi0**2*LpH0) * rhop

        # Define initial conditions
        sol0 = np.array([Pc0i , rpi0 , LpH0 , rt0])

        def burnOutLong(t, y, settings, optVars):
            # Extract grain shape
            Lp  = optVars['Lp']

            # Compute event
            if len(y) == 3:
                event = Lp - y[2]
            else:
                event = Lp - y[1]
            return event
        burnOutLong.terminal = True
        burnOutLong.direction = 0
        
        def burnOutLat(t, y, settings, optVars):
            # Extract grain shape
            rpe = optVars['rpe']

            # Compute event
            event = rpe - y[1]
            return event
        burnOutLat.terminal = True
        burnOutLat.direction = 0
        
        # Determine pressure evolution and grain length burnt
        sol = solve_ivp(pressureBurningEvolEndBurn, np.array([0 , tMax]), sol0, args=(settings, optVars), method=settings['ivpSolver'], events=(burnOutLong, burnOutLat), rtol=settings['relTol'], atol=settings['absTol'], max_step=0.1, dense_output=True)
        if np.size(sol['t_events'][1]) > 0:
            tEvent = sol['t'][-1]
            sol0Cig = np.array([sol['y'][0,-1] , sol['y'][2,-1] , sol['y'][3,-1]])
            solCig = solve_ivp(pressureBurningEvolCig, np.array([tEvent , tMax]), sol0Cig, args=(settings, optVars), method=settings['ivpSolver'], events=burnOutLong, rtol=settings['relTol'], atol=settings['absTol'], max_step=0.1, dense_output=True)
            
            # Update sol to include also last radius status
            oldRow = solCig['y'][1,:].copy()
            newRow = np.ones((1, len(solCig['t'])))*sol['y'][1,-1]
            solCig['y'][1,:] = newRow
            solCig['y'] = np.vstack([solCig['y'] , oldRow])
            
        elif np.size(sol['t_events'][0]) > 0:
            tEvent = sol['t'][-1]
            sol0Cyl = np.array([sol['y'][0,-1] , sol['y'][1,-1] , sol['y'][3,-1]])
            solCyl = solve_ivp(pressureBurningEvolCyl, np.array([tEvent , tMax]),sol0Cyl, args=(settings, optVars), method=settings['ivpSolver'], events=burnOutLat, rtol=settings['relTol'], atol=settings['absTol'], max_step=0.1, dense_output=True)
            
            # Update sol to include also last length status
            solCyl['y'] = np.vstack([solCyl['y'] , np.ones((1, len(solCyl['t'])))*sol['y'][2,-1]])
    
        if np.size(sol['t_events'][1]) > 0:
            sol['t'] = np.append(sol['t'], solCig['t'])
            sol['y'] = np.append(sol['y'], solCig['y'], axis=1)
        elif np.size(sol['t_events'][0]) > 0:
            sol['t'] = np.append(sol['t'], solCyl['t'])
            sol['y'] = np.append(sol['y'], solCyl['y'], axis=1)
        
    if sol.status == -1:
        print('[ERROR] Integration exit with an error.\n')
        return
    
    # Extract IVP solution
    t   = sol['t']
    sol = sol['y']
    
    if settings['grainShape'] == 'cig':
        mP = np.pi*rpe**2*sol[1, :] * rhop
        
    elif settings['grainShape'] == 'cyl':
        mP = np.pi*(rpe**2 - sol[1, :]**2)*Lp * rhop
        
    else:
        mP = np.pi*(rpe**2*Lp - sol[1, :]**2*sol[2, :]) * rhop

    # Compute chamber radii
    rInCh  = rpe + 2*thLiner
    rOutCh = rInCh + 2*thCh
    
    # Save radii in dict
    chamber['rInCh']  = rInCh
    chamber['rOutCh'] = rOutCh

    # Size the nozzle
    nzl = nozzleDesign(settings, optVars, nzl, chamber, At0)

    # Compute chamber length
    Lch = LaddCh + nzlCoveredFraction*nzl['Lnzl'] + Lp

    # Compute chamber mass
    mCh = np.pi*(rOutCh**2 - rInCh**2)*Lch * rhoCh

    # Compute liner mass
    mLin = np.pi*(rInCh**2 - rpe**2)*Lp * rhoLin

    # Save parameters in chamber dictionary
    chamber['Lch']   = Lch
    chamber['mCh']   = mCh
    chamber['mLin']  = mLin
    chamber['mProp'] = mP
    chamber['rpe']   = rpe
    chamber['Lp']    = Lp

    return chamber, nzl, t, sol


def enginePerformance(settings, chamber, nzl, t, sol):
    '''
    Evaluates engine performances: total and specific impulses, thrust, mass evolution,
    center of gravity (xcg), and moments of inertia (Ixx, Iyy, Izz) over time.
    '''

    perfo = {}

    # SETTINGS
    etacS = settings['etacS']
    pe = settings['Pe']
    patm = settings['Patm']
    g0 = settings['g0']
    grainShape = settings['grainShape']

    # NOZZLE
    at = nzl['At']
    nzlLoss = nzl['nzlLoss']
    nzlEps = nzl['nzlEps']
    lnzl = nzl['Lnzl']
    mNzl = nzl['mNzl']

    # CHAMBER
    lch = chamber['Lch']
    mCh = chamber['mCh']
    mLin = chamber['mLin']
    rInCh = chamber['rInCh']
    rOutCh = chamber['rOutCh']
    mProp = chamber['mProp']  # (nt,) array over time

    # FIXED LINER/PROPELLANT GEOMETRY
    rpe = chamber['rpe']
    lp = chamber['Lp']

    # TIME-VARYING GEOMETRY
    pc = sol[0, :] * 1e5
    nt = len(t)

    if grainShape == 'cig':
        y = sol[1, :]
        rt = sol[2, :]
        xProp = y / 2
        rMean = rpe
        IxxProp = 0.5 * mProp * rpe**2
    elif grainShape == 'cyl':
        rpi = sol[1, :]
        rt = sol[2, :]
        xProp = np.full(nt, lp / 2)
        rMean = (rpi + rpe) / 2
        IxxProp = 0.5 * mProp * rMean**2
    else:  # endBurn
        rpi = sol[1, :]
        LbH = sol[2, :]
        rt = sol[3, :]
        xProp = LbH / 2
        rMean = (rpi + rpe) / 2
        IxxProp = 0.5 * mProp * rMean**2

    # Convert pressure for interpolation
    pci = pc * 1e-5
    R, Tc, gam = [], [], []
    for P in pci:
        R.append(interpMat('R', settings, P))
        Tc.append(interpMat('Tc', settings, P))
        gam.append(interpMat('gamma', settings, P))
    R, Tc, gam = np.array(R), np.array(Tc), np.array(gam)

    # Cstar
    cStar = np.sqrt(gam * R * Tc) / (gam * np.sqrt((2 / (gam + 1))**((gam + 1) / (gam - 1))))

    # Thrust coefficient
    cThrust = np.sqrt(
        2 * gam**2 / (gam - 1) * (2 / (gam + 1))**((gam + 1) / (gam - 1)) *
        (1 - (pe / pc)**((gam - 1) / gam))
    ) + (pe - patm) / pc * nzlEps

    # Thrust and flow
    thrust = cThrust * pc * at * nzlLoss
    mfrp = pc * at / (etacS * cStar)
    isp = thrust / (mfrp * g0)
    itot = trapz(thrust, t)

    # Exhaust Mach number and exit pressure
    nzlEpsRes = lambda me: nzlEps - 1 / me * np.sqrt(
        ((1 + (gam - 1) / 2 * me**2) / (1 + (gam - 1) / 2))**((gam + 1) / (gam - 1))
    )
    meGuess = 2 * np.ones_like(gam)
    me = fsolve(nzlEpsRes, meGuess)
    peArr = pc * (1 + (gam - 1) / 2 * me**2)**(-gam / (gam - 1)) * 1e-5

    # FIXED COMPONENT CG POSITIONS
    xNzl = -lnzl / 2
    xCh = (lch - lnzl) / 2
    xLin = xCh

    # Initialize arrays
    xcg = np.zeros(nt)
    IxxTot = np.zeros(nt)
    IyyTot = np.zeros(nt)
    IzzTot = np.zeros(nt)

    # FIXED INERTIAS
    IxxNzl = 0.5 * mNzl * rInCh**2
    IyyNzl = (1/12) * mNzl * (3 * rInCh**2 + lnzl**2)

    IxxCh = 0.5 * mCh * rInCh**2
    IyyCh = (1/12) * mCh * (3 * (rInCh**2 + rOutCh**2) + lch**2)

    IxxLin = 0.5 * mLin * rpe**2
    IyyLin = (1/12) * mLin * (3 * rpe**2 + lp**2)

    for i in range(nt):
        # Total mass
        mtot = mNzl + mCh + mLin + mProp[i]

        # xcg
        xcg[i] = (mNzl * xNzl + mCh * xCh + mLin * xLin + mProp[i] * xProp[i]) / mtot

        # Distances from CG
        dNzl = xNzl - xcg[i]
        dCh = xCh - xcg[i]
        dLin = xLin - xcg[i]
        dProp = xProp[i] - xcg[i]

        # Propellant transverse inertia (Iyy/Izz)
        if grainShape == 'cig':
            IyyProp = (1/12) * mProp[i] * (3 * rpe**2 + y[i]**2)
        elif grainShape == 'cyl':
            IyyProp = 0.5 * mProp[i] * rMean[i]**2
        else:  # endBurn
            IyyProp = (1/12) * mProp[i] * (3 * rpe**2 + LbH[i]**2)

        # Apply parallel axis theorem
        IxxTot[i] = IxxNzl + mNzl * dNzl**2 + \
                    IxxCh  + mCh  * dCh**2 + \
                    IxxLin + mLin * dLin**2 + \
                    IxxProp[i] + mProp[i] * dProp**2

        IyyTot[i] = IyyNzl + mNzl * dNzl**2 + \
                    IyyCh  + mCh  * dCh**2 + \
                    IyyLin + mLin * dLin**2 + \
                    IyyProp + mProp[i] * dProp**2

        IzzTot[i] = IyyTot[i]  # axisymmetry assumption

    # OUTPUT
    perfo.update({
        't': t,
        'T': thrust,
        'mfrp': mfrp,
        'Isp': isp,
        'Itot': itot,
        'Pc': pc * 1e-5,
        'Me': me,
        'Pe': peArr,
        'tb': t,
        'xcg': xcg,
        'Ixx': IxxTot,
        'Iyy': IyyTot,
        'Izz': IzzTot,
        'mProp': mProp,
        'mass': mCh + mLin + mNzl + mProp,
    })

    return perfo




def engineSim(settings, optVars):
    '''
    Simulates engine performances and sizing. It collects and runs all previous functions.
    '''
    # Design the engine
    chamber, nzl, t, sol = engineDesign(settings, optVars)

    # Compute engine performance
    perfo = enginePerformance(settings, chamber, nzl, t, sol)

    return chamber, nzl, perfo

    

