# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 15:25:52 2026

Codigo: Modelo dinámico y análisis de estabilidad de la distribución 
volumétrica intracraneal y su interacción con la hemodinámica cerebral

En este codigo se definiran funciones asociadas a los parametros para un 
mejor control para analizar como modificaciones de los parametros asociados 
a valores iniciales estandar pueden producir cambios importantes en el sistema

@author: Ojeda Augusto Gabriel. Pantozzi Jeremias Martin
"""


# ========================================
#           Librerias utilizadas
# ========================================

import numpy as np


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


PARAMETROS_BASALES = {

    # ------------------------------------
    # Volumenes de referencia
    # ------------------------------------

    "Va0": 20.0,
    "Vc0": 100.0,
    "Vv0": 30.0,
    "W0": 250.0,
    "Vven0": 25.0,
    "Vsas0": 35.0,

    # ------------------------------------
    # Presiones de referencia
    # ------------------------------------

    "Psas0": 9.5,
    "delta_Pbr0": 0.996,
    "delta_Pv0": 6.504,

    # ------------------------------------
    # Distensibilidades y elastancia
    # ------------------------------------

    "Can": 20 / (64 - 10.496),
    "Cv": 5.0,
    "Cbr": 5.0,
    "kE": 0.05,

    # ------------------------------------
    # Resistencias vasculares adaptadas
    # ------------------------------------

    "Ra": 29 / 750,
    "Rpre0": 34 / 750,
    "Rpost": 13 / 749.6982,
    "Rb": 6.504 / 749.6982,

    # ------------------------------------
    # Circulacion intersticial y LCR
    # ------------------------------------

    "Rbf": 1200 / 60,
    "Rout": 2.1 / 0.3018,
    "If": 0.0042 * 60,

    # ------------------------------------
    # Filtracion capilar
    # ------------------------------------

    "Kf": 0.0498 / (30 - 10.496 - 15),
    "Omega": 15.0,

    # ------------------------------------
    # Resistencia ventricular - Doron 2021
    # ------------------------------------

    "Rven0": 250 / 60,
    "alpha_v": 10 / 60,
    "beta_v": 0.048,

    # ------------------------------------
    # Polinomio ventricular - Doron 2021
    # ------------------------------------

    "av": 3e-7,
    "bv": -1e-4,
    "cv": 0.0181,
    "dv": -0.1159,

    # ------------------------------------
    # Autorregulacion cerebral
    # ------------------------------------

    "Qn": 12.5 * 60,
    "tau": 20 / 60,
    "g": 1.0,
    "Ad": 5.0,
    "Ac": 0.5
}


# ========================================
#      Generador de parametros
# ========================================

def parametros(**modificaciones):

    p = PARAMETROS_BASALES.copy()

    for nombre, valor in modificaciones.items():

        if nombre not in p:
            raise KeyError(
                f"Parametro desconocido: {nombre}"
            )

        p[nombre] = valor

    validar_parametros(p)

    return p #Este codigo permite modificar uno o mas parametros para esto escribimos el nombre dentro de la funcion e igualamos a un valor. 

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


def validar_parametros(p):

    positivos = [
        "Va0", "Can", "Cv", "Cbr",
        "kE", "Ra", "Rpre0", "Rpost",
        "Rb", "Rbf", "Rout", "Rven0",
        "Qn", "tau", "Ad", "Ac", "Psas0"
    ]

    no_negativos = [
        "Kf", "If", "g", "alpha_v",
        "beta_v", "Omega", "Vc0",
        "Vv0", "W0", "Vven0", "Vsas0"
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
            "una compliance objetivo positiva."
        )

    return True
