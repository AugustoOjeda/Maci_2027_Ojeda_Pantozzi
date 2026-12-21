# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 15:25:52 2026

Codigo: Modelo dinámico y análisis de estabilidad de la distribución 
volumétrica intracraneal y su interacción con la hemodinámica cerebral

En este codigo se podra encontrar el modelo no lineal utilizado para el 
analisis

@author: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin
"""

# ================================
#     Librerias utilizadas
# ================================

import numpy as np

# ==============================================
# Indentificacion de estados salidas y entradas
# ==============================================

ESTADOS = [
    "Va", "Vv", "W",
    "Vven", "Vsas", "Ca"
]

SALIDAS = [
    "CBV", "VLCR", "VBR", "Vtot"
]

ENTRADAS = [
    "Pao", "Pss"
]

PA_POR_MMHG = 133.322387415

# Ecuacion de salida (57), seccion 1.4:
# y = C @ x + d(p), con D = 0. Vc = Vc0 y Vcel son constantes.
# Orden de estados: Va, Vv, W, Vven, Vsas, Ca.
C = np.array([
    [1, 1, 0, 0, 0, 0],  # CBV
    [0, 0, 0, 1, 1, 0],  # VLCR
    [1, 1, 1, 1, 0, 0],  # VBR
    [1, 1, 1, 1, 1, 0],  # Vtot
], dtype=float)
C.setflags(write=False)

ETIQUETAS_SALIDAS = {
    "CBV": ("Volumen sanguíneo cerebral", "mL"),
    "VLCR": ("Volumen total de LCR", "mL"),
    "VBR": ("Volumen encerrado por la superficie pial", "mL"),
    "Vtot": ("Volumen intracraneal total", "mL"),
}
ETIQUETAS_ESTADOS = {
    "Va": ("Volumen arterial-arteriolar", "mL"),
    "Vv": ("Volumen venoso-venular", "mL"),
    "W": ("Volumen intersticial", "mL"),
    "Vven": ("Volumen ventricular", "mL"),
    "Vsas": ("Volumen subaracnoideo", "mL"),
    "Ca": ("Distensibilidad arterial-arteriolar", "mL/mmHg"),
}


def termino_independiente_salida(p):
    return np.array([p["Vc0"], 0., p["Vcel"] + p["Vc0"],
                     p["Vcel"] + p["Vc0"]], dtype=float)


def salidas(t, x, p, u=None):
    """Ecuacion (57): y = C x + d. No depende directamente de t ni de u.

    x: vector (6,) o matriz (6, N), por ejemplo solve_ivp(...).y.
    Devuelve respectivamente (4,) o (4, N), siempre en orden SALIDAS.
    """
    x = np.asarray(x, dtype=float)
    d = termino_independiente_salida(p)
    if x.ndim == 1 and x.shape == (len(ESTADOS),):
        return C @ x + d
    if x.ndim == 2 and x.shape[0] == len(ESTADOS):
        return C @ x + d[:, None]
    raise ValueError("x debe tener dimensiones (6,) o (6, N).")


# ================================
#      Definicion del modelo
# ================================

def radio(V):

    return np.cbrt(
        (3 * V * 1e-6) / (4 * np.pi)
    )

def geometria(x, p):

    Va, Vv, W, Vven, Vsas, Ca = x

    CBV, VLCR, VBR, Vtot = salidas(0, x, p)

    delta_Vbr = VBR - p["VBR0"]

    delta_Vtot = (
        delta_Vbr
        + Vsas
        - p["Vsas0"]
    )

    Ri = radio(Vven)
    Re = radio(VBR)

    phi = W / (W + p["Vcel"])

    return {
        "CBV": CBV,
        "VLCR": VLCR,
        "VBR": VBR,
        "Vtot": Vtot,
        "delta_Vbr": delta_Vbr,
        "delta_Vtot": delta_Vtot,
        "Ri": Ri,
        "Re": Re,
        "phi": phi
    }

def mecanica_parenquima(geo, Psas, p):

    # Radios basales
    a = p["a"]
    b = p["b"]

    # Parametros mecanicos
    G = p["G"]
    M = p["M"]

    # Desplazamientos de las fronteras
    ui = geo["Ri"] - a
    ue = geo["Re"] - b

    # Deformacion volumetrica media
    E = (
        3 * (b**2 * ue - a**2 * ui)
        / (b**3 - a**3)
    )

    # Presion intersticial media
    pbar = p["pbar0"] + (
        Psas - p["Psas0"]
        + M * E
        - 4 * G * ue / b
    ) / p["alpha"]

    # Tension total media
    Sbar = (
        Psas
        + (4 * G / 3) * E
        - 4 * G * ue / b
    )

    # Tension radial periventricular
    Si = Psas + 4 * G * (
        ui / a - ue / b
    )

    return {
        "ui": ui,
        "ue": ue,
        "E": E,
        "pbar": pbar,
        "Sbar": Sbar,
        "Si": Si
    }

def transporte_intersticial(W, geo, pbar, Pven, Psas, p):

    # Radios de referencia
    a = p["a"]
    b = p["b"]

    # Constantes geometricas
    m1 = 3 * (b**2 - a**2) / (2 * (b**3 - a**3))

    m2 = 3 * (b**5 - a**5) / (5 * (b**3 - a**3))

    # Conductividad del parenquima
    kh = p["k0"] * W / p["W0"]

    # Conductancias de las interfaces
    Gep = p["Gep0"] * (geo["Ri"] / a)**2

    Gpi = p["Gpi0"] * (geo["Re"] / b)**2

    # Coeficientes de la matriz
    M11 = 4 * np.pi * kh + Gep * (1/a - m1)

    M12 = -8 * np.pi * kh * a**3 + Gep * (a**2 - m2)

    M21 = 4 * np.pi * kh - Gpi * (1/b - m1)

    M22 = -8 * np.pi * kh * b**3 - Gpi * (b**2 - m2)

    # Construccion del sistema matricial
    M = np.array([
        [M11, M12],
        [M21, M22]
    ])

    B = np.array([
        Gep * (Pven - pbar),
        Gpi * (pbar - Psas)
    ])

    # Resolucion del sistema lineal
    d, c = np.linalg.solve(M, B)

    # Presiones intersticiales en las fronteras
    pint = pbar + d * (1/a - m1) + c * (a**2 - m2)

    pext = pbar + d * (1/b - m1) + c * (b**2 - m2)

    # Caudales
    Qep = Gep * (Pven - pint)

    Qbf = Gpi * (pext - Psas)

    return {
        "d": d,
        "c": c,
        "m1": m1,
        "m2": m2,
        "pint": pint,
        "pext": pext,
        "Qep": Qep,
        "Qbf": Qbf,
        "kh": kh,
        "Gep": Gep,
        "Gpi": Gpi
    }

def variables_algebraicas(t, x, p, u):

    Va, Vv, W, Vven, Vsas, Ca = x

    Pao, Pss = u(t)

    geo = geometria(x, p)

    Psas = p["Psas0"] * np.exp(
        p["kE"] * geo["delta_Vtot"]
    )

    mec = mecanica_parenquima(geo, Psas, p)

    pbar = mec["pbar"]
    Sbar = mec["Sbar"]
    Si = mec["Si"]

    delta_Vbr = geo["delta_Vbr"]
    delta_Vtot = geo["delta_Vtot"]

    # 4. Presión arterial
    Pa = Sbar + Va / Ca

    # 5. Presión venosa
    Pv = (
    Sbar
    + p["Pv0"]
    - p["Psas0"]
    + (Vv - p["Vv0"]) / p["Cv"]
    )
    
    # 6. Presión ventricular

    Ri = geo["Ri"]

    Aven = 4 * np.pi * Ri**2

    T = (
        p["Gamma"]
        + p["kstretch"] * (Aven / p["Ae"] - 1)
        )

    Pven = Si + 2 * T / (Ri * PA_POR_MMHG)

    # 7. Resistencia precapilar
    Rpre = p["Rpre0"] * (p["Va0"] / Va)**2

    # 8. Resistencia ventricular (parametros de la tabla, mismos valores).
    Rven = p["Rven0"] + p["alpha_v"] * np.exp(p["beta_v"] * Sbar)
    
    # 9. Presión capilar
    Pc = (
       Pa / Rpre
       + Pv / p["Rpost"]
       + p["Kf"] * (pbar + p["Omega"])
       - p["If"]
       ) / (
       1 / Rpre
       + 1 / p["Rpost"]
       + p["Kf"]
         )

    # 10. Caudales vasculares
    Q1 = (Pao - Pa) / p["Ra"]

    Q2 = (Pa - Pc) / Rpre

    Q3 = (Pc - Pv) / p["Rpost"]

    Q4 = max(Pv - max(Sbar, Pss), 0) / p["Rb"]

    # 11. Filtración capilar
    Jf = p["Kf"] * (Pc - pbar - p["Omega"])

    # 12. Circulación de líquidos intracraneales


    hid = transporte_intersticial(
      W, geo, pbar, Pven, Psas, p
     )

    Qbf = hid["Qbf"]

    Qep = hid["Qep"]

    Qven = (Pven - Psas) / Rven

    Qout = max(Psas - Pss, 0) / p["Rout"]


    # 13. Autorregulación cerebral
    e = (Q2 - p["Qn"]) / p["Qn"]

    A = p["Ad"] if e < 0 else p["Ac"]

    Ca_obj = p["Can"] * (
        1 - A * np.tanh(p["g"] * e / A)
    )

    # 14. Salidas del modelo (sección 1.4 del informe)
    CBV = geo["CBV"]
    VLCR = geo["VLCR"]
    VBR = geo["VBR"]
    Vtot = geo["Vtot"]
    # Magnitudes auxiliares: no forman parte del vector y.
    CBF = Q2
    PIC = Psas
    PPC = Pao - PIC

    # Se conserva la clave anterior para compatibilidad.
    V = CBV

    return {
        "CBV": CBV,
        "VLCR": VLCR,
        "VBR": VBR,
        "Vtot": Vtot,
        "CBF": CBF,
        "PIC": PIC,
        "PPC": PPC,
        "Ca": Ca,
        "Pa": Pa,
        "Pc": Pc,
        "Pv": Pv,
        "pbar": pbar,
        "Sbar": Sbar,
        "Si": Si,
        "T": T,
        "Ri": geo["Ri"],
        "Re": geo["Re"],
        "phi": geo["phi"],
        "E": mec["E"],
        "Psas": Psas,
        "Pven": Pven,
        "Q1": Q1,
        "Q2": Q2,
        "Q3": Q3,
        "Q4": Q4,
        "Jf": Jf,
        "Qbf": Qbf,
        "Qven": Qven,
        "Qout": Qout,
        "Rpre": Rpre,
        "Rven": Rven,
        "Ca_obj": Ca_obj,
        "e": e,
        "V": V,
        "Qep": Qep,
        "pint": hid["pint"],
        "pext": hid["pext"],
        "kh": hid["kh"],
        "Gep": hid["Gep"],
        "Gpi": hid["Gpi"],
        "d": hid["d"],
        "c": hid["c"],
        "delta_Vtot": delta_Vtot,
        "Pao": Pao,
        "Pss": Pss,
        "delta_Vbr": delta_Vbr,
         }

def modelo(t, x, p, u):

    z = variables_algebraicas(t, x, p, u)

    Ca = x[5]

    dVa_dt = z["Q1"] - z["Q2"]

    dVv_dt = z["Q3"] - z["Q4"]

    dW_dt = z["Jf"] + z["Qep"] - z["Qbf"]

    dVven_dt = p["If"] - z["Qven"] - z["Qep"]

    dVsas_dt = (
        z["Qven"]
        + z["Qbf"]
        - z["Qout"]
    )

    dCa_dt = (z["Ca_obj"] - Ca) / p["tau"]

    return np.array([
        dVa_dt,
        dVv_dt,
        dW_dt,
        dVven_dt,
        dVsas_dt,
        dCa_dt
    ])

def crear_entrada(Pao0, Paof, tcambio, Pss0=7.4, Pssf=None):

    if Pssf is None:
        Pssf = Pss0

    def entrada(t):

        if t < tcambio:
            Pao = Pao0
            Pss = Pss0
        else:
            Pao = Paof
            Pss = Pssf

        return Pao, Pss

    return entrada


def verificar_balances(t, x, p, u):

    z = variables_algebraicas(t, x, p, u)
    dx = modelo(t, x, p, u)

    error_capilar = (
        z["Q2"]
        - z["Q3"]
        - z["Jf"]
        - p["If"]
    )

    error_global = (
        np.sum(dx[:5])
        - (z["Q1"] - z["Q4"] - z["Qout"])
    )

    return {
        "error_capilar": error_capilar,
        "error_global": error_global
    }


# =============================================================
# Herramientas compartidas de equilibrio (utilizadas en 2D y 3D)
# =============================================================

PARAMETROS_REQUERIDOS = (
    'Va0', 'Vv0', 'Vc0', 'W0', 'Vven0', 'Vsas0', 'Vcel', 'VBR0',
    'Psas0', 'kE', 'a', 'b', 'G', 'M', 'alpha', 'pbar0', 'Pv0', 'Cv',
    'Gamma', 'kstretch', 'Ae', 'k0', 'Gep0', 'Gpi0', 'Ra', 'Rpre0',
    'Rpost', 'Rb', 'Rout', 'Kf', 'Omega', 'If', 'Qn', 'Can', 'Ad',
    'Ac', 'g', 'tau', 'Rven0', 'alpha_v', 'beta_v'
)
DIAGNOSTICOS = ('CBF', 'PIC', 'PPC', 'Ca', 'Pa', 'Pc', 'Pv', 'pbar',
                'Psas', 'Pven', 'Sbar', 'Si', 'T', 'Jf', 'Qep', 'Qbf',
                'Qven', 'Qout', 'Rven', 'phi', 'delta_Vtot')


def verificar_parametros_modelo(p):
    faltantes = [n for n in PARAMETROS_REQUERIDOS if n not in p]
    if faltantes:
        raise ValueError('parametros.py incompatible; faltan: ' + ', '.join(faltantes))
    if not all(np.isfinite(p[n]) for n in PARAMETROS_REQUERIDOS):
        raise ValueError('Todos los parámetros del modelo deben ser finitos.')


def entrada_constante(Pao, Pss):
    """Entradas fijas para calcular cada equilibrio o trayectoria local."""
    return crear_entrada(Pao, Pao, 0., Pss0=Pss, Pssf=Pss)


def estado_referencia(p):
    return np.array([p['Va0'], p['Vv0'], p['W0'], p['Vven0'],
                     p['Vsas0'], p['Can']], dtype=float)


def escalas_residuos(p):
    escalas = np.array([p['Qn'], p['Qn'], p['If'], p['If'], p['If'],
                        p['Can'] / p['tau']], dtype=float)
    if not np.all(np.isfinite(escalas)) or np.any(escalas <= 0):
        raise ValueError('Las escalas de residuos deben ser positivas y finitas.')
    return escalas


def admisible(x, z):
    """Dominio físico básico del modelo; no implica estabilidad ni validez clínica."""
    x = np.asarray(x)
    if x.shape != (len(ESTADOS),) or not np.all(np.isfinite(x)) or np.any(x <= 0):
        return False
    if not all(np.isfinite(v) for v in z.values()):
        return False
    return (z['T'] > 0 and z['kh'] > 0 and z['Gep'] > 0 and z['Gpi'] > 0
            and 0 < z['phi'] < 1 and 0 < z['Ri'] < z['Re'])


def hallar_equilibrio(p, Pao, Pss, x_estimado=None, tol_residuo=1e-8):
    """Resuelve f(x,u)=0; verifica residuos normalizados y admisibilidad.

    Se intenta primero en coordenadas normalizadas; si falla, en coordenadas
    logarítmicas para mantener positivos los estados. No se acepta una raíz
    solamente por el indicador de éxito del solver.
    """
    from scipy.optimize import root

    verificar_parametros_modelo(p)
    x_ref = estado_referencia(p)
    escalas = escalas_residuos(p)
    semilla = x_ref if x_estimado is None else np.asarray(x_estimado, dtype=float)
    if (semilla.shape != x_ref.shape or not np.all(np.isfinite(semilla))
            or np.any(semilla <= 0) or np.any(x_ref <= 0)):
        raise ValueError('Las semillas y estados de referencia deben ser positivos y finitos.')
    u = entrada_constante(Pao, Pss)
    r = dict(Pao=float(Pao), Pss=float(Pss), Xe=np.full(len(ESTADOS), np.nan),
             Ye=np.full(len(SALIDAS), np.nan), auxiliares={}, residuo=np.inf,
             convergencia=False, raiz_valida=False, admisible=False,
             estado='FALLO NUMERICO', mensaje='')
    for logaritmica in (False, True):
        try:
            with np.errstate(over='raise', divide='raise', invalid='raise'):
                q0 = np.log(semilla / x_ref) if logaritmica else semilla / x_ref
                def recuperar(q):
                    return x_ref * (np.exp(q) if logaritmica else q)
                sol = root(lambda q: modelo(0, recuperar(q), p, u) / escalas,
                           q0, tol=1e-10)
                xe = recuperar(sol.x)
                residuo = float(np.max(np.abs(modelo(0, xe, p, u) / escalas)))
                if not np.isfinite(residuo):
                    continue
                valido = bool(np.all(np.isfinite(xe)) and residuo <= tol_residuo)
                if residuo < r['residuo']:
                    r.update(Xe=xe, residuo=residuo, convergencia=bool(sol.success),
                             raiz_valida=valido, mensaje=str(sol.message))
                if not valido:
                    continue
                if np.any(xe <= 0):
                    r.update(estado='NO ADMISIBLE')
                    continue
                z = variables_algebraicas(0, xe, p, u)
                if not admisible(xe, z):
                    r.update(estado='NO ADMISIBLE')
                    continue
                ye = salidas(0, xe, p, u)
                r.update(Xe=xe, Ye=ye, residuo=residuo, convergencia=bool(sol.success),
                         raiz_valida=True, admisible=True, estado='ADMISIBLE',
                         auxiliares={k: z[k] for k in DIAGNOSTICOS},
                         mensaje=str(sol.message))
                return r
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError, ValueError) as exc:
            if not r['mensaje']:
                r['mensaje'] = str(exc)
    return r


def calcular_rama(p, presiones, P_basal, Pss, x_estimado=None):
    """Continuación simple desde P_basal en las dos direcciones de Pao.

    Devuelve un registro por presión. Los fallos se mantienen como huecos,
    y nunca se usan como semillas del siguiente paso.
    """
    presiones = np.unique(np.append(np.asarray(presiones, dtype=float), P_basal))
    if not np.all(np.isfinite(presiones)):
        raise ValueError('El barrido de presiones debe ser finito.')
    basal = hallar_equilibrio(p, P_basal, Pss, x_estimado)
    if not basal['admisible']:
        raise RuntimeError(f"No se encontró equilibrio basal admisible: "
                           f"{basal['estado']}; residuo={basal['residuo']:.3e}; "
                           f"{basal['mensaje']}")
    resultados = [basal]
    for barrido in (presiones[presiones < P_basal][::-1], presiones[presiones > P_basal]):
        semilla = basal['Xe'].copy()
        for Pao in barrido:
            r = hallar_equilibrio(p, Pao, Pss, semilla)
            resultados.append(r)
            if r['admisible']:
                semilla = r['Xe'].copy()
    return sorted(resultados, key=lambda r: r['Pao'])


def extraer_rama(rama):
    """Pao, estados, salidas y magnitudes auxiliares; NaN marca puntos rechazados."""
    Pao = np.array([r['Pao'] for r in rama])
    X = np.full((len(rama), len(ESTADOS)), np.nan)
    Y = np.full((len(rama), len(SALIDAS)), np.nan)
    Z = {k: np.full(len(rama), np.nan) for k in DIAGNOSTICOS}
    for i, r in enumerate(rama):
        if r['admisible']:
            X[i], Y[i] = r['Xe'], r['Ye']
            for k in DIAGNOSTICOS:
                Z[k][i] = r['auxiliares'][k]
    return Pao, X, Y, Z
