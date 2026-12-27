"""
Funciones comunes para el análisis no lineal en el espacio de los 3 volúmenes.

Volúmenes de estudio: las salidas de volumen del resumen, ec. (56)-(57),
    y1 = CBV  = Va + Vc + Vv                         sangre
    y2 = VLCR = VVEN + VSAS                          líquido cefalorraquídeo
    y3 = VBR  = Vcel + Vc + Va + Vv + W + VVEN       encerrado por la superficie pial
    y4 = Vtot = VBR + VSAS
Para el espacio de fase 3D se usan por defecto (CBV, VLCR, VBR): sangre, LCR y
parénquima. Se puede cambiar la terna en VOL_3D (por ejemplo ('CBV','VLCR','W')).

El sistema tiene 6 estados x = [Va, Vv, W, VVEN, VSAS, Ca]; el espacio de los
3 volúmenes es una proyección de R^6 a R^3 (y = C x + c0).
"""
import os
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

# --- importar el modelo (mismo directorio que este archivo) -----------------
try:
    _AQUI = os.path.dirname(os.path.abspath(__file__))
except NameError:                      # ejecución por celdas sin __file__
    _AQUI = os.getcwd()
if _AQUI not in sys.path:
    sys.path.insert(0, _AQUI)

from modelo_hemodinamia import PAR, x0, u0, f, algebraicas, jacobianos, ESTADOS  # noqa: E402

# Filas de C y c0 de la ec. (56), más W por si se quiere usarlo como eje
_FILAS = {
    'CBV':  ([1, 1, 0, 0, 0, 0], lambda p: p['Vc']),
    'VLCR': ([0, 0, 0, 1, 1, 0], lambda p: 0.0),
    'VBR':  ([1, 1, 1, 1, 0, 0], lambda p: p['Vcel'] + p['Vc']),
    'Vtot': ([1, 1, 1, 1, 1, 0], lambda p: p['Vcel'] + p['Vc']),
    'W':    ([0, 0, 1, 0, 0, 0], lambda p: 0.0),
}
ETIQ = {'CBV': 'CBV', 'VLCR': 'V$_{LCR}$', 'VBR': 'V$_{BR}$', 'Vtot': 'V$_{tot}$', 'W': 'W'}

VOL_3D = ('CBV', 'VLCR', 'VBR')        # terna de volúmenes para el espacio de fase
NOMBRES_VOL = list(VOL_3D)


def C_vol(nombres=VOL_3D, p=PAR):
    """Matriz C (k x 6) y vector c0 (k,) tales que y = C x + c0."""
    C = np.array([_FILAS[n][0] for n in nombres], dtype=float)
    c0 = np.array([_FILAS[n][1](p) for n in nombres])
    return C, c0


def volumenes(X, nombres=VOL_3D, p=PAR):
    """X: (6,) o (6, N). Devuelve los volúmenes pedidos, (k,) o (k, N)."""
    C, c0 = C_vol(nombres, p)
    X = np.asarray(X)
    return C @ X + (c0[:, None] if X.ndim == 2 else c0)


def condicion_inicial(dCBV, dLCR, dW, xe=x0, p=PAR):
    """Estado inicial perturbando sangre (dCBV), LCR (dLCR) y líquido
    intersticial (dW) respecto de xe. Como Vcel y Vc son constantes, la
    variación de VBR es dVBR = dCBV + dVVEN + dW.
    dCBV se reparte entre Va y Vv, y dLCR entre VVEN y VSAS, en proporción a
    sus valores de equilibrio. Ca arranca en su valor de equilibrio."""
    x = np.array(xe, dtype=float).copy()
    sa = x[0] / (x[0] + x[1])
    x[0] += dCBV * sa
    x[1] += dCBV * (1 - sa)
    sv = x[3] / (x[3] + x[4])
    x[3] += dLCR * sv
    x[4] += dLCR * (1 - sv)
    x[2] += dW
    return x


def simular(x_ini, T=1500.0, u=u0, n=4000, rtol=1e-8, atol=1e-10):
    """Integra x' = f(x,u) con u constante. Devuelve t (malla log + 0) y X (6,N).
    Se usa Radau porque el sistema es rígido (constantes de tiempo de ms a horas)."""
    u = np.asarray(u, dtype=float)
    sol = solve_ivp(f, (0.0, T), x_ini, args=(lambda t: u,), method='Radau',
                    rtol=rtol, atol=atol, dense_output=True)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    t = np.concatenate([[0.0], np.logspace(-4, np.log10(T), n - 1)])
    return t, sol.sol(t)


def equilibrio(x_semilla=x0, u=u0):
    """Resuelve f(x,u) = 0 con fsolve. Devuelve (xe, residuo, convergió)."""
    u = np.asarray(u, dtype=float)
    F = lambda x: f(0.0, x, lambda t: u)
    xe, info, ier, msg = fsolve(F, x_semilla, full_output=True, xtol=1e-12)
    return xe, np.abs(F(xe)).max(), ier == 1


def condiciones_iniciales(D_CBV=4.0, D_LCR=15.0, D_W=10.0):
    """Conjunto de perturbaciones iniciales: 8 vértices de un cubo (+-D) y 6
    puntos sobre los ejes (+-2D). Devuelve lista de (etiqueta, familia, dCBV, dLCR, dW)."""
    cis = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            for s3 in (-1, 1):
                cis.append((f'({s1:+d},{s2:+d},{s3:+d})', 'cubo',
                            s1 * D_CBV, s2 * D_LCR, s3 * D_W))
    for k, (d, nom) in enumerate(zip((D_CBV, D_LCR, D_W), ('sangre', 'LCR', 'intersticio'))):
        for s in (-1, 1):
            dv = [0.0, 0.0, 0.0]
            dv[k] = 2 * s * d
            cis.append((f'{nom} {2*s*d:+.0f} mL', 'eje', *dv))
    return cis
