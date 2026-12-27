"""
Modelo de hemodinamia cerebral y volúmenes intracraneales en forma de EDO explícita.

    x' = f(x, u)        x = [Va, Vv, W, VVEN, VSAS, Ca]
    y  = h(x)           y = volúmenes (estados + volúmenes agregados)
    u  = [Pao, Pss]     (opcional: u3 = I_inf, infusión de LCR en el SAS)

Todas las magnitudes intermedias (presiones, tensiones, perfil radial de presión
intersticial, caudales) se calculan algebraicamente a partir de (x, u) dentro de
`algebraicas(x, u)`. Ninguna depende de x'.

Unidades: mL, mmHg, min. Radios en m. ks, Gamma en N/m.
Ecuaciones referidas al Resumen (R##) y al desarrollo largo (L##).
"""
import numpy as np

# ---------------------------------------------------------------------------
# 1) Parámetros de la Tabla 1 y calibración del estado basal (L211-L237)
# ---------------------------------------------------------------------------
cP = 133.322387415          # Pa/mmHg

P = dict(
    # volúmenes basales [mL]
    Va0=15.0, Vc=9.0, Vv0=36.0, W0=232.0, Vcel=928.0, VVEN0=33.0, VSAS0=217.0,
    # presiones basales [mmHg]
    Pao0=93.0, Pss0=7.4, Pa0=64.0, Pc0=30.0, Pv0=17.0, PSAS0=9.5,
    p0=10.496, Omega=15.0,
    # otros
    Cv=5.0, kE=0.05,
    Qn=750.0, If=0.35, Jf0=0.0498,
    GSI=3000.0, nu=0.3, alpha=1.0,
    ks=190.0, Gamma=0.064,
    kD0=1e-11, Gep0=0.02,
    GAR=1.5, Ad=5.0, Ac=0.5, tau=1.0/3.0,
    RVEN0_s=250.0, alpha_v=10.0, beta_v=0.048,   # Doron (A2), mmHg s/mL
)


def calibrar(P):
    p = dict(P)
    p['VBR0'] = p['Vcel'] + p['W0'] + p['Va0'] + p['Vc'] + p['Vv0'] + p['VVEN0']
    p['a'] = (3e-6 * p['VVEN0'] / (4 * np.pi)) ** (1 / 3)
    p['b'] = (3e-6 * p['VBR0'] / (4 * np.pi)) ** (1 / 3)
    a, b = p['a'], p['b']
    p['VrefSI'] = 4 * np.pi / 3 * (b**3 - a**3)                   # m^3
    p['m1'] = 3 * (b**2 - a**2) / (2 * (b**3 - a**3))
    p['m2'] = 3 * (b**5 - a**5) / (5 * (b**3 - a**3))
    p['G'] = p['GSI'] / cP
    p['M'] = 2 * p['G'] * p['nu'] / (1 - 2 * p['nu']) + 2 * p['G']
    p['kh0'] = p['kD0'] * cP * 60e6                                # mL/(min mmHg m)
    Q30 = p['Qn'] - p['Jf0'] - p['If']
    p['Can'] = p['Va0'] / (p['Pa0'] - p['PSAS0'])
    p['Ra'] = (p['Pao0'] - p['Pa0']) / p['Qn']
    p['Rpre0'] = (p['Pa0'] - p['Pc0']) / p['Qn']
    p['Rpost'] = (p['Pc0'] - p['Pv0']) / Q30
    p['Rb'] = (p['Pv0'] - p['PSAS0']) / Q30
    p['Rout'] = (p['PSAS0'] - p['Pss0']) / (p['If'] + p['Jf0'])
    p['Kf'] = p['Jf0'] / (p['Pc0'] - p['p0'] - p['Omega'])
    p['g'] = p['GAR'] / p['Can']
    # caudal transependimario basal z (L229-L234): ecuación lineal en z
    RVEN_b = (p['RVEN0_s'] + p['alpha_v'] * np.exp(p['beta_v'] * p['PSAS0'])) / 60
    e0 = -p['Jf0'] / (6 * p['kh0'] * p['VrefSI'])
    h1a, h2a = 1 / a - p['m1'], a**2 - p['m2']
    # z = Gep0*[PSAS0 + (If - z)RVEN - p0 - d0*h1a - e0*h2a],  d0 = z/(4 pi kh0) + 2 e0 a^3
    G0 = p['Gep0']
    num = G0 * (p['PSAS0'] + p['If'] * RVEN_b - p['p0'] - 2 * e0 * a**3 * h1a - e0 * h2a)
    den = 1 + G0 * RVEN_b + G0 * h1a / (4 * np.pi * p['kh0'])
    z = num / den
    d0 = z / (4 * np.pi * p['kh0']) + 2 * e0 * a**3
    pb0 = p['p0'] + d0 * (1 / b - p['m1']) + e0 * (b**2 - p['m2'])
    p['Gpi0'] = (p['Jf0'] + z) / (pb0 - p['PSAS0'])
    PVEN0 = p['PSAS0'] + (p['If'] - z) * RVEN_b
    Teff0 = cP * a * (PVEN0 - p['PSAS0']) / 2
    p['Astar'] = 4 * np.pi * a**2 / (1 + (Teff0 - p['Gamma']) / p['ks'])
    p['Qep0'], p['PVEN0'] = z, PVEN0
    p['Vl0'] = p['Va0'] + p['Vv0'] + p['W0'] + p['VVEN0'] + p['VSAS0']
    return p


PAR = calibrar(P)
x0 = np.array([PAR['Va0'], PAR['Vv0'], PAR['W0'], PAR['VVEN0'], PAR['VSAS0'], PAR['Can']])
u0 = np.array([PAR['Pao0'], PAR['Pss0']])

pos = lambda z: max(z, 0.0)


# ---------------------------------------------------------------------------
# 2) Relaciones algebraicas: todo en función de (x, u), nunca de x'
# ---------------------------------------------------------------------------
def algebraicas(x, u, p=PAR):
    Va, Vv, W, VVEN, VSAS, Ca = x
    Pao, Pss = u[0], u[1]
    Iinf = u[2] if len(u) > 2 else 0.0
    a, b, G, M, al = p['a'], p['b'], p['G'], p['M'], p['alpha']

    # geometría (R13-R18)
    VBR = p['Vcel'] + W + Va + p['Vc'] + Vv + VVEN
    Ri = (3e-6 * VVEN / (4 * np.pi)) ** (1 / 3)
    Re = (3e-6 * VBR / (4 * np.pi)) ** (1 / 3)
    ui, ue = Ri - a, Re - b
    E = 3 * (b**2 * ue - a**2 * ui) / (b**3 - a**3)

    # presión subaracnoidea (R19), DeltaVtot = suma de estados de volumen - basal
    dVtot = (Va + Vv + W + VVEN + VSAS) - p['Vl0']
    PSAS = p['PSAS0'] * np.exp(p['kE'] * dVtot)

    # cierre mecánico (R10-R12)
    pbar = p['p0'] + (PSAS - p['PSAS0'] + M * E - 4 * G * ue / b) / al
    Si = PSAS + 4 * G * (ui / a - ue / b)
    S = PSAS + 4 * G / 3 * E - 4 * G * ue / b

    # vascular (R20, R25, R7, R22)
    Pa = S + Va / Ca
    Pv = S + (p['Pv0'] - p['PSAS0']) + (Vv - p['Vv0']) / p['Cv']
    Rpre = p['Rpre0'] * (p['Va0'] / Va) ** 2
    Kf, Rpost = p['Kf'], p['Rpost']
    Pc = (Pa / Rpre + Pv / Rpost + Kf * (pbar + p['Omega']) - p['If']) / (1 / Rpre + 1 / Rpost + Kf)

    Q1 = (Pao - Pa) / p['Ra']
    Q2 = (Pa - Pc) / Rpre
    Q3 = (Pc - Pv) / Rpost
    Q4 = pos(Pv - max(S, Pss)) / p['Rb']
    Jf = Kf * (Pc - pbar - p['Omega'])

    # ventrículo (R32-R33)
    Ai = 4 * np.pi * Ri**2
    Teff = p['Gamma'] + p['ks'] * (Ai / p['Astar'] - 1)
    PVEN = Si + 2 * Teff / (cP * Ri)

    # cierre hidráulico radial: sistema lineal 2x2 en (d, e)  (L125)
    kh = p['kh0'] * W / p['W0']
    Gep = p['Gep0'] * (Ri / a) ** 2
    Gpi = p['Gpi0'] * (Re / b) ** 2
    h1a, h2a = 1 / a - p['m1'], a**2 - p['m2']
    h1b, h2b = 1 / b - p['m1'], b**2 - p['m2']
    A = np.array([[4 * np.pi * kh + Gep * h1a, -8 * np.pi * kh * a**3 + Gep * h2a],
                  [4 * np.pi * kh - Gpi * h1b, -8 * np.pi * kh * b**3 - Gpi * h2b]])
    rhs = np.array([Gep * (PVEN - pbar), Gpi * (pbar - PSAS)])
    d, e = np.linalg.solve(A, rhs)
    pa_ = pbar + d * h1a + e * h2a
    pb_ = pbar + d * h1b + e * h2b
    Qep = Gep * (PVEN - pa_)
    QBF = Gpi * (pb_ - PSAS)

    # LCR (R44-R47)
    RVEN = (p['RVEN0_s'] + p['alpha_v'] * np.exp(p['beta_v'] * S)) / 60
    QVEN = (PVEN - PSAS) / RVEN
    Qout = pos(PSAS - Pss) / p['Rout']

    # autorregulación (R5-R6)
    eps = (Q2 - p['Qn']) / p['Qn']
    Aeps = p['Ad'] if eps < 0 else p['Ac']
    Ca_star = p['Can'] * (1 - Aeps * np.tanh(p['g'] * eps / Aeps))

    return dict(VBR=VBR, PSAS=PSAS, pbar=pbar, Si=Si, S=S, Pa=Pa, Pv=Pv, Pc=Pc,
                PVEN=PVEN, Q1=Q1, Q2=Q2, Q3=Q3, Q4=Q4, Jf=Jf, Qep=Qep, QBF=QBF,
                QVEN=QVEN, Qout=Qout, d=d, e=e, kh=kh, Ca_star=Ca_star, eps=eps,
                Iinf=Iinf, detA=np.linalg.det(A))


# ---------------------------------------------------------------------------
# 3) Ecuación de estado y de salida
# ---------------------------------------------------------------------------
def f(t, x, u_fun=lambda t: u0, p=PAR):
    u = u_fun(t)
    z = algebraicas(x, u, p)
    dVa = z['Q1'] - z['Q2']
    dVv = z['Q3'] - z['Q4']
    dW = z['Jf'] + z['Qep'] - z['QBF']            # = Jf + 6 kh Vref e  (identidad)
    dVVEN = p['If'] - z['Qep'] - z['QVEN']
    dVSAS = z['QVEN'] + z['QBF'] - z['Qout'] + z['Iinf']
    dCa = (z['Ca_star'] - x[5]) / p['tau']
    return np.array([dVa, dVv, dW, dVVEN, dVSAS, dCa])


def h(x, p=PAR):
    """Salidas de volumen: y = C x + c0 (afín en x)."""
    Va, Vv, W, VVEN, VSAS, Ca = x
    CBV = Va + p['Vc'] + Vv
    VLCR = VVEN + VSAS
    VBR = p['Vcel'] + W + Va + p['Vc'] + Vv + VVEN
    Vtot = VBR + VSAS
    return np.array([Va, Vv, W, VVEN, VSAS, CBV, VLCR, VBR, Vtot])


SALIDAS = ['Va', 'Vv', 'W', 'VVEN', 'VSAS', 'CBV', 'VLCR', 'VBR', 'Vtot']
ESTADOS = ['Va', 'Vv', 'W', 'VVEN', 'VSAS', 'Ca']


def jacobianos(x, u, p=PAR, rel=1e-6):
    """Linealización numérica (diferencias centrales): A = df/dx, B = df/du."""
    n, m = len(x), len(u)
    A, B = np.zeros((n, n)), np.zeros((n, m))
    for j in range(n):
        dx = np.zeros(n); dx[j] = rel * max(abs(x[j]), 1e-3)
        A[:, j] = (f(0, x + dx, lambda t: u, p) - f(0, x - dx, lambda t: u, p)) / (2 * dx[j])
    for j in range(m):
        du = np.zeros(m); du[j] = rel * max(abs(u[j]), 1e-3)
        B[:, j] = (f(0, x, lambda t: u + du, p) - f(0, x, lambda t: u - du, p)) / (2 * du[j])
    return A, B
