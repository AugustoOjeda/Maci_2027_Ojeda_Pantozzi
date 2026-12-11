# -*- coding: utf-8 -*-
"""
Created on Sun Dec 6 15:25:52 2026

Codigo: Modelo dinamico y analisis de estabilidad de la distribucion
volumetrica intracraneal y su interaccion con la hemodinamica cerebral.

Parametrizacion fisiologica candidata 

@author: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin
"""

# ========================================
#           Librerias utilizadas
# ========================================

import numpy as np

PA_POR_MMHG = 133.322387415


# ========================================
#        Parametros fisiologicos
# ========================================

# Unidades:
# Tiempo: min
# Volumen: mL
# Presion: mmHg
# Caudal: mL/min
# Resistencia: mmHg*min/mL
# Distensibilidad: mL/mmHg
# Radios: m
# Tension ependimaria: N/m


PARAMETROS_BASALES = {

    # ------------------------------------
    # Volumenes de referencia - Hladky
    # ------------------------------------

    "Va0": 15.0,
    "Vc0": 9.0,
    "Vv0": 36.0,
    "W0": 232.0,
    "Vven0": 33.0,
    "Vsas0": 217.0,
    "VBR0": 1253.0,

    # ------------------------------------
    # Presiones de referencia
    # ------------------------------------

    "Pao0": 93.0,
    "Pa0": 64.0,
    "Pc0": 30.0,
    "Pv0": 17.0,
    "Pss0": 7.4,
    "Psas0": 9.5,
    "pbar0": 10.496,

    # ------------------------------------
    # Distensibilidad y elastancia
    # ------------------------------------

    "Cv": 5.0,
    "kE": 0.05,

    # ------------------------------------
    # Caudales basales
    # ------------------------------------

    "Qn": 750.0,
    "If": 0.35,
    "Jf0": 0.0498,

    # ------------------------------------
    # Filtracion capilar
    # ------------------------------------

    "Omega": 15.0,

    # ------------------------------------
    # Mecanica del parenquima - Shahim
    # ------------------------------------

    "G_SI": 3000.0,
    "nu": 0.3,
    "alpha": 1.0,

    # ------------------------------------
    # Transporte intersticial
    # ------------------------------------

    "kdarcy_SI": 1e-11,
    "Gep0": 0.02,

    # ------------------------------------
    # Mecanica ventricular - Bouzerar
    # ------------------------------------

    "Gamma": 0.064,
    "kstretch": 190.0,

    # ------------------------------------
    # Autorregulacion - Ursino y Lodi
    # ------------------------------------

    "G_AR": 1.5,
    "tau": 20 / 60,
    "Ad": 5.0,
    "Ac": 0.5
}


# Parametros derivados que tambien pueden
# modificarse para realizar experimentos

MODIFICABLES = {
    "Kf", "g",
    "Ra", "Rpre0", "Rpost", "Rb", "Rout",
    "Can", "Ae", "Gpi0"
}


# ========================================
#        Generador de parametros
# ========================================

def parametros(**modificaciones):

    p = PARAMETROS_BASALES.copy()

    desconocidos = (
        set(modificaciones)
        - set(p)
        - MODIFICABLES
    )

    if desconocidos:
        raise KeyError(
            f"Parametros desconocidos: {desconocidos}"
        )

    # Modificacion de parametros independientes

    for nombre, valor in modificaciones.items():

        if nombre in p:
            p[nombre] = valor

    # Verificaciones previas al calculo

    for nombre, valor in p.items():

        if not np.isfinite(valor):
            raise ValueError(
                f"{nombre} debe ser finito."
            )

    if not -1 < p["nu"] < 0.5:
        raise ValueError(
            "Coeficiente de Poisson fuera de rango."
        )

    positivos = [
        "Va0", "Vv0", "W0", "Vven0",
        "Vsas0", "VBR0", "G_SI",
        "kdarcy_SI", "kstretch",
        "Qn", "alpha", "Cv", "tau",
        "Psas0", "Gep0", "If"
    ]

    for nombre in positivos:

        if p[nombre] <= 0:
            raise ValueError(
                f"{nombre} debe ser positivo."
            )

    # ========================================
    #         Parametros geometricos
    # ========================================

    p["Vcel"] = (
        p["VBR0"]
        - p["Va0"]
        - p["Vc0"]
        - p["Vv0"]
        - p["W0"]
        - p["Vven0"]
    )

    if p["Vcel"] <= 0:
        raise ValueError(
            "El volumen celular debe ser positivo."
        )

    p["Vtot0"] = p["VBR0"] + p["Vsas0"]

    p["phi0"] = (
        p["W0"] / (p["W0"] + p["Vcel"])
    )

    # Radio ventricular basal [m]

    p["a"] = np.cbrt(
        3 * p["Vven0"] * 1e-6 / (4 * np.pi)
    )

    # Radio cerebral basal [m]

    p["b"] = np.cbrt(
        3 * p["VBR0"] * 1e-6 / (4 * np.pi)
    )

    # ========================================
    #         Parametros mecanicos
    # ========================================

    # Modulo de corte [mmHg]

    p["G"] = p["G_SI"] / PA_POR_MMHG

    # Primer parametro de Lame

    p["lam"] = (
        2 * p["G"] * p["nu"]
        / (1 - 2 * p["nu"])
    )

    # Modulo elastico longitudinal

    p["M"] = p["lam"] + 2 * p["G"]

    # ========================================
    #         Parametros hidraulicos
    # ========================================

    # Conversion de conductividad de Darcy

    p["k0"] = (
        p["kdarcy_SI"]
        * PA_POR_MMHG
        * 60
        * 1e6
    )

    # Resistencia ventricular - Doron

    p["Rven0"] = 250 / 60
    p["alpha_v"] = 10 / 60
    p["beta_v"] = 0.048

    # ========================================
    #      Calibracion poromecanica basal
    # ========================================

    a = p["a"]
    b = p["b"]
    k0 = p["k0"]

    m1 = (
        3 * (b**2 - a**2)
        / (2 * (b**3 - a**3))
    )

    m2 = (
        3 * (b**5 - a**5)
        / (5 * (b**3 - a**3))
    )

    # Coeficientes del perfil radial

    hi = np.array([
        1/a - m1,
        a**2 - m2
    ])

    he = np.array([
        1/b - m1,
        b**2 - m2
    ])

    # Matriz asociada a la ley de Darcy

    D = 4 * np.pi * k0 * np.array([
        [1, -2*a**3],
        [1, -2*b**3]
    ])

    # Resistencia ventricular basal

    Rven_basal = (
        p["Rven0"]
        + p["alpha_v"] * np.exp(
            p["beta_v"] * p["Psas0"]
        )
    )

    def perfil_basal(q):

        dc = np.linalg.solve(
            D,
            [q, p["Jf0"] + q]
        )

        Pven = (
            p["Psas0"]
            + (p["If"] - q) * Rven_basal
        )

        return dc, Pven

    def residual(q):

        dc, Pven = perfil_basal(q)

        pint = p["pbar0"] + hi @ dc

        return (
            q - p["Gep0"] * (Pven - pint)
        )

    # Resolucion de la ecuacion afin

    pendiente = residual(1) - residual(0)

    if np.isclose(pendiente, 0):
        raise ValueError(
            "No se puede calibrar el flujo transependimario."
        )

    q = -residual(0) / pendiente

    dc, Pven0 = perfil_basal(q)

    pint0 = p["pbar0"] + hi @ dc

    pext0 = p["pbar0"] + he @ dc

    # Conductancia de la interfaz pial

    p["Gpi0"] = (
        (p["Jf0"] + q)
        / (pext0 - p["Psas0"])
    )

    # Tension ependimaria basal

    T0 = (
        (Pven0 - p["Psas0"])
        * PA_POR_MMHG
        * a / 2
    )

    # Area elastica de referencia

    p["Ae"] = (
        4 * np.pi * a**2
        / (
            1 + (T0 - p["Gamma"])
            / p["kstretch"]
        )
    )

    # Magnitudes basales de referencia

    p["Qep0"] = q
    p["Qbf0"] = p["Jf0"] + q
    p["Qven0"] = p["If"] - q

    p["Pven0"] = Pven0
    p["pint0"] = pint0
    p["pext0"] = pext0

    p["T0"] = T0
    p["Rven_basal"] = Rven_basal

    # ========================================
    #        Calibracion vascular
    # ========================================

    Q3_0 = (
        p["Qn"]
        - p["Jf0"]
        - p["If"]
    )

    if Q3_0 <= 0:
        raise ValueError(
            "Caudal poscapilar basal no admisible."
        )

    # Distensibilidad arterial

    p["Can"] = (
        p["Va0"]
        / (p["Pa0"] - p["Psas0"])
    )

    # Resistencias vasculares

    p["Ra"] = (
        (p["Pao0"] - p["Pa0"])
        / p["Qn"]
    )

    p["Rpre0"] = (
        (p["Pa0"] - p["Pc0"])
        / p["Qn"]
    )

    p["Rpost"] = (
        (p["Pc0"] - p["Pv0"])
        / Q3_0
    )

    p["Rb"] = (
        (
            p["Pv0"]
            - max(p["Psas0"], p["Pss0"])
        )
        / Q3_0
    )

    # Resistencia de salida del LCR

    p["Rout"] = (
        (p["Psas0"] - p["Pss0"])
        / (p["If"] + p["Jf0"])
    )

    # Coeficiente de filtracion capilar

    gradiente_basal = (
        p["Pc0"]
        - p["pbar0"]
        - p["Omega"]
    )

    if gradiente_basal <= 0:
        raise ValueError(
            "Gradiente de filtracion basal no admisible."
        )

    p["Kf"] = p["Jf0"] / gradiente_basal

    # ========================================
    #          Autorregulacion
    # ========================================

    p["g"] = p["G_AR"] / p["Can"]

    # ========================================
    #    Modificaciones experimentales
    # ========================================

    # Se aplican despues de la calibracion
    # para no compensar la perturbacion.

    for nombre, valor in modificaciones.items():

        if nombre in MODIFICABLES:
            p[nombre] = valor

    validar_parametros(p)

    return p


# ========================================
#    Generador de condiciones iniciales
# ========================================

def condiciones_iniciales(p=None, **modificaciones):

    if p is None:
        p = parametros()

    estados = {
        "Va": p["Va0"],
        "Vv": p["Vv0"],
        "W": p["W0"],
        "Vven": p["Vven0"],
        "Vsas": p["Vsas0"],
        "Ca": p["Can"]
    }

    for nombre, valor in modificaciones.items():

        if nombre not in estados:
            raise KeyError(
                f"Estado desconocido: {nombre}"
            )

        estados[nombre] = valor

    return np.array([
        estados["Va"],
        estados["Vv"],
        estados["W"],
        estados["Vven"],
        estados["Vsas"],
        estados["Ca"]
    ], dtype=float)


# ========================================
#        Validacion de parametros
# ========================================

def validar_parametros(p):

    positivos = [
        "Va0", "Vv0", "W0",
        "Vven0", "Vsas0", "Vcel",
        "VBR0", "Vtot0",
        "Can", "Cv", "kE",
        "Ra", "Rpre0", "Rpost",
        "Rb", "Rout", "Rven0",
        "Qn", "tau", "Ad", "Ac",
        "Psas0", "If",
        "G", "M", "alpha",
        "a", "b", "Ae",
        "k0", "Gep0", "Gpi0",
        "kstretch", "T0"
    ]

    no_negativos = [
        "Kf", "Jf0", "g", "G_AR",
        "Omega", "Vc0", "Gamma",
        "alpha_v", "beta_v"
    ]

    for nombre, valor in p.items():

        if not np.isfinite(valor):
            raise ValueError(
                f"{nombre} no es un valor finito."
            )

    for nombre in positivos:

        if p[nombre] <= 0:
            raise ValueError(
                f"{nombre} debe ser mayor que cero."
            )

    for nombre in no_negativos:

        if p[nombre] < 0:
            raise ValueError(
                f"{nombre} no puede ser negativo."
            )

    if p["Ac"] >= 1:

        raise ValueError(
            "Ac debe ser menor que 1 para mantener "
            "una distensibilidad objetivo positiva."
        )

    if not 0 < p["a"] < p["b"]:

        raise ValueError(
            "Geometria cerebral no admisible."
        )

    if not 0 < p["phi0"] < 1:

        raise ValueError(
            "Porosidad basal no admisible."
        )

    return True